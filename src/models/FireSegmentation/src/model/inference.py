import numpy as np
import torch
import cv2
import math
from pathlib import Path
from .pidnet import PIDNet
from .config import config


from time import time

class BC_predictor:
    def __init__(self, weights_path):
        """
        Initialize the custom model wrapper.

        :param model: The PyTorch model class.
        :param weights_path: Path to the model weights.
        :param config_path: Path to the YAML configuration file.
        """
        
        self.num_classes = config.num_classes
        self.image_mean = config.image_mean
        self.image_std = config.image_std
        self.image_width = config.image_width
        self.image_height = config.image_height

        # Initialize the model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.network = PIDNet(m=2, n=3, num_classes=self.num_classes, planes=32, ppm_planes=96, head_planes=128, augment=False, channels=4)
        
        # Load weights
        checkpoint = torch.load(weights_path, map_location=torch.device('cpu'), weights_only=False)
        keys = ['model_state_dict', 'model', 'state_dict']
        for key in keys:
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break
        self.network.load_state_dict(checkpoint, strict=False)
        self.network.augment = False
        self.network = self.network.to(self.device)
        self.network.eval()

    def preprocess(self, img):
        img = torch.nn.functional.interpolate(
            img.float(),  # make sure it's float32 for interpolation
            size=(self.image_height, self.image_width),
            mode="bilinear",
            align_corners=False
        )
        mean = torch.tensor(self.image_mean, dtype=torch.float32, device=img.device).view(1, -1, 1, 1)
        std = torch.tensor(self.image_std, dtype=torch.float32, device=img.device).view(1, -1, 1, 1)
        img = img / 255.0
        img = (img - mean) / std
        return img.to(torch.float32).cuda()

    def preprocess_rgb(self, img, overlap=0.1):
        h_img, w_img = img.shape[-2:]  # already a tensor in (B, C, H, W)
        pw = int(w_img // 4)
        ph = int((self.image_height / self.image_width) * pw)

        self._preprocess_metadata = {
            "original_size": (h_img, w_img),
            "patch_size": (ph, pw),
            "overlap": overlap,
            "positions": [],
            "padded_shape": None,
        }

        stride_h = int(ph * (1 - overlap))
        stride_w = int(pw * (1 - overlap))

        pad_h = (math.ceil((h_img - ph) / stride_h) * stride_h + ph) - h_img
        pad_w = (math.ceil((w_img - pw) / stride_w) * stride_w + pw) - w_img

        img = torch.nn.functional.pad(img, (0, pad_w, 0, pad_h), value=0)
        padded_h, padded_w = img.shape[-2:]
        self._preprocess_metadata["padded_shape"] = (padded_h, padded_w)

        patches = []
        for y in range(0, padded_h - ph + 1, stride_h):
            for x in range(0, padded_w - pw + 1, stride_w):
                patch = img[:, :, y:y+ph, x:x+pw]
                self._preprocess_metadata["positions"].append((y, x))
                patches.append(patch)

        batch = torch.cat(patches, dim=0)
        batch = torch.nn.functional.interpolate(
            batch, size=(self.image_height, self.image_width),
            mode='bilinear', align_corners=False
        )

        # Normalize 4 channels
        mean = torch.tensor(self.image_mean, device=batch.device).view(1, -1, 1, 1)
        std = torch.tensor(self.image_std, device=batch.device).view(1, -1, 1, 1)
        batch = (batch / 255.0 - mean) / std

        return batch.to(torch.float32).cuda()

    def postprocess(self, output, original_size):
        """
        Postprocess the model output to match the original image size.

        :param output: Raw model output tensor.
        :param original_size: Original image size (height, width).
        :return: Processed numpy array of predictions.
        """
        out = output.permute(0, 2, 3, 1)[0]
        pred = torch.argmax(out, dim=2).repeat(3,1,1).permute(1, 2, 0)
        pred = pred * 255
        npred = pred.detach().cpu().numpy().astype(int)
        npred = cv2.resize(npred, original_size, interpolation=cv2.INTER_NEAREST)
        return npred

    def postprocess_rgb(self, output, _):
        """
        Merge patch predictions into one full-size mask.

        :param output: Model output tensor (N, C, H, W).
        :param _: Unused original size argument, handled via metadata.
        :return: Full-resolution predicted mask (H, W, 3).
        """
        ph, pw = self._preprocess_metadata["patch_size"]
        padded_h, padded_w = self._preprocess_metadata["padded_shape"]
        positions = self._preprocess_metadata["positions"]
        original_h, original_w = self._preprocess_metadata["original_size"]

        # Initialize accumulator
        full_pred = torch.zeros((output.shape[1], padded_h, padded_w), device=output.device)
        count = torch.zeros_like(full_pred)
        output = torch.nn.functional.interpolate(output, size=(ph, pw), mode='nearest')
        for i, (y, x) in enumerate(positions):
            full_pred[:, y:y+ph, x:x+pw] += output[i]
            count[:, y:y+ph, x:x+pw] += 1

        full_pred /= count
        pred_mask = torch.argmax(full_pred, dim=0)  # (H, W)
        # Convert to 3-channel RGB-style mask
        pred_rgb = pred_mask.repeat(3, 1, 1).permute(1, 2, 0) * 255
        # pred_rgb = pred_rgb.detach().cpu().numpy().astype(np.uint8) # default
        pred_rgb = pred_rgb.detach().cpu().numpy().astype(int) # to match flood masks
        pred_rgb = pred_rgb[:original_h, :original_w]  # crop back to original size
        return pred_rgb

    def predictCv2(self, input_img, modality='RGB'):
        """
        Predict segmentation for the input image.

        :param input_img: Input image in numpy format (H x W x C).
        :return: Segmentation map in numpy format.
        """

        input_img = input_img[:, :, ::-1].copy() 

        original_size = (input_img.shape[1], input_img.shape[0])  # Width, Height
        preprocess, postprocess = (self.preprocess, self.postprocess) if original_size[0] < 1500 else (self.preprocess_rgb, self.postprocess_rgb)
        if modality == 'IR':
            input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2GRAY)
            input_img = torch.from_numpy(input_img).unsqueeze(0).unsqueeze(0)
            b, _, h, w = input_img.shape
            zero_rgb = torch.zeros((b, 3, h, w), dtype=input_img.dtype, device=input_img.device)
            input_img = torch.cat((zero_rgb, input_img), dim=1).float()
        elif modality == 'RGB':
            input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
            input_img = torch.from_numpy(input_img).permute(2, 0, 1).unsqueeze(0)
            b, c, h, w = input_img.shape
            zero_ir = torch.zeros((b, 1, h, w), dtype=input_img.dtype, device=input_img.device)
            input_img = torch.cat((input_img, zero_ir), dim=1).float()
        input_img = preprocess(input_img)
        with torch.no_grad():
            output = self.network(input_img)
        output = postprocess(output, original_size)
        return output
