import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms

def load_and_preprocess_image(image_path, img_size=128):
    """Load and preprocess an image for morphing detection."""
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])  # Normalize to [-1, 1]
    ])
    
    image = Image.open(image_path).convert('RGB')
    return transform(image)

def create_morphed_image(img1_path, img2_path, alpha=0.5, img_size=128):
    """Create a morphed image by blending two images."""
    # Load and preprocess images
    img1 = load_and_preprocess_image(img1_path, img_size)
    img2 = load_and_preprocess_image(img2_path, img_size)
    
    # Blend images
    morphed = alpha * img1 + (1 - alpha) * img2
    
    # Convert back to PIL for visualization
    morphed = morphed / 2 + 0.5  # Denormalize
    morphed = transforms.ToPILImage()(morphed)
    
    return morphed

def visualize_morphing_process(model, img1_path, img2_path, config):
    """Visualize the morphing process and detection results."""
    # Load original images
    img1 = Image.open(img1_path).convert('RGB')
    img2 = Image.open(img2_path).convert('RGB')
    
    # Create morphed images with different blend ratios
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    
    plt.figure(figsize=(15, 8))
    
    for i, alpha in enumerate(alphas):
        if alpha == 0.0:
            morphed = img1
            title = "Image 1 (100%)"
        elif alpha == 1.0:
            morphed = img2
            title = "Image 2 (100%)"
        else:
            morphed = create_morphed_image(img1_path, img2_path, alpha, config.img_size)
            title = f"Morphed ({alpha*100:.0f}% Image 1, {(1-alpha)*100:.0f}% Image 2)"
        
        # Detect morphing
        transform = transforms.Compose([
            transforms.Resize((config.img_size, config.img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        
        is_morphed, probability = detect_morphing(model, img1_path if alpha == 0.0 else 
                                                 (img2_path if alpha == 1.0 else morphed), 
                                                 transform, config)
        
        # Display image
        plt.subplot(1, 5, i+1)
        plt.imshow(morphed)
        plt.axis('off')
        
        # Add title with detection result
        result = "MORPHED" if is_morphed else "REAL"
        color = "red" if is_morphed else "green"
        plt.title(f"{title}\nDetection: {result}\nConf: {probability:.2f}", color=color, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f'{config.results_dir}/morphing_process.png')
    plt.show()

def detect_morphing_batch(model, image_paths, transform, config):
    """Detect morphing in a batch of images."""
    model.eval()
    results = []
    
    with torch.no_grad():
        for img_path in image_paths:
            # Load and preprocess the image
            image = Image.open(img_path).convert('RGB')
            image = transform(image).unsqueeze(0).to(config.device)
            
            # Predict
            output = model(image)
            probability = output.item()
            is_morphed = probability > 0.5
            
            results.append({
                'image_path': img_path,
                'is_morphed': is_morphed,
                'probability': probability
            })
    
    return results

def visualize_detection_results(results, config):
    """Visualize detection results for a batch of images."""
    num_images = len(results)
    cols = min(5, num_images)
    rows = (num_images + cols - 1) // cols
    
    plt.figure(figsize=(15, 3 * rows))
    
    for i, result in enumerate(results):
        # Load and display the image
        image = Image.open(result['image_path']).convert('RGB')
        
        plt.subplot(rows, cols, i+1)
        plt.imshow(image)
        plt.axis('off')
        
        # Add title with detection result
        img_name = os.path.basename(result['image_path'])
        detection = "MORPHED" if result['is_morphed'] else "REAL"
        color = "red" if result['is_morphed'] else "green"
        
        plt.title(f"{img_name}\n{detection}\nConf: {result['probability']:.2f}", 
                  color=color, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f'{config.results_dir}/batch_detection.png')
    plt.show()