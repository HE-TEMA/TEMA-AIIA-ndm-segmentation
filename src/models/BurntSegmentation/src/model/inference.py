import numpy as np
import torch
import cv2
from .pidnet import PIDNet



class BC_predictor:
    def __init__(self, weights_path):
        """
        Initialize the custom model wrapper.

        :param model: The PyTorch model class.
        :param weights_path: Path to the model weights.
        :param config_path: Path to the YAML configuration file.
        """
        
        self.num_classes = 2
        # Use RAS mean/std
        self.image_mean = np.array([0.4951, 0.509, 0.4397])
        self.image_std = np.array([0.176, 0.1487, 0.218])
        self.image_width = 1280
        self.image_height = 720

        # Initialize the model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # Removed channels=4, matched pidnet_s config
        self.network = PIDNet(m=2, n=3, num_classes=self.num_classes, planes=32, ppm_planes=96, head_planes=128, augment=False)
        
        # Load weights
        checkpoint = torch.load(weights_path, map_location=torch.device('cpu'), weights_only=False)
        keys = ['model_state_dict', 'model', 'state_dict']
        for key in keys:
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break
        
        if 'model.conv1.0.weight' in checkpoint:
            checkpoint = {k.replace('model.', ''): v for k, v in checkpoint.items()}
            
        self.network.load_state_dict(checkpoint, strict=False)
        self.network.augment = False
        self.network = self.network.to(self.device)
        self.network.eval()

    

    def normalize(self, img):
        """
        Normalize the image using the provided mean and std.

        :param img: Input image in numpy format (H x W x C).
        :return: Normalized image.
        """
        img = img.to(torch.float32) / 255.0
        img = (img - torch.from_numpy(self.image_mean).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)) / torch.from_numpy(self.image_std).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        return img
        
    def preprocess(self, raw_img):
        """
        Preprocess the input image for the model.

        :param raw_img: Input raw image in numpy format (H x W x C).
        :return: Preprocessed tensor for model input.
        """
        
        img = cv2.resize(
            (cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)), 
            (self.image_width, self.image_height), 
            interpolation=cv2.INTER_LINEAR)
        img = img[None, :]       
        img = torch.from_numpy(img).permute(0, 3, 1, 2)
        img = self.normalize(img)
        return img.to(device=self.device, dtype=torch.float)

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

    def predictCv2(self, input_img):
        """
        Predict segmentation for the input image.

        :param input_img: Input image in numpy format (H x W x C).
        :return: Segmentation map in numpy format.
        """
        input_img = input_img[:, :, ::-1].copy()

        original_size = (input_img.shape[1], input_img.shape[0])  # Width, Height
        preprocessed = self.preprocess(input_img)
        with torch.no_grad():
            output = self.network(preprocessed)
        return self.postprocess(output, original_size)

