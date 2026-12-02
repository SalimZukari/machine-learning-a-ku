import torch
import torch.nn as nn
from torchvision.io import read_image, ImageReadMode
import matplotlib.pyplot as plt

image = read_image("ML.jpg", mode=ImageReadMode.GRAY).type(torch.FloatTensor)
x = image.unsqueeze_(0)

#Gx
sf = torch.tensor(
    [[[ 1., 0., -1.],
      [ 2., 0., -2.],
      [ 1., 0., -1.]]], requires_grad=False
)
#Gy
sf2 = torch.tensor(
    [[[ 1.,  2.,  1.],
      [ 0.,  0.,  0.],
      [-1., -2., -1.]]], requires_grad=False
)
print(f"G_x shape original:\n {sf}")
print(f"G_y shape original:\n {sf2}")
sf_flipped = torch.flip(sf, [1, 2])
sf2_flipped = torch.flip(sf2, [1, 2])
print(f"G_x shape flipped:\n {sf_flipped}")
print(f"G_y shape flipped:\n {sf2_flipped}")
sobel_kernels = torch.stack([sf_flipped, sf2_flipped], dim=0)
sobel_kernels = torch.stack([sf, sf2], dim=0)
print(f"G_x shape: {sf.shape}")
print(f"G_y shape: {sf2.shape}")
print(f"Sobel kernels shape: {sobel_kernels.shape}")
conv = nn.Conv2d(1, 2, kernel_size=3, padding='same', bias=False)
conv.weight = nn.Parameter(sobel_kernels, requires_grad=False)

c = conv(x)  # shape: (1, 2, H, W)
print(c.shape)
squared_c = torch.square(c)

sum_of_squares = torch.sum(squared_c, dim=1)

sobel_magnitude = torch.sqrt(sum_of_squares)


plt.figure(figsize=(8, 6))



plt.imshow(c[0,0].numpy(), cmap='gray')
plt.title('Sobel Gx')
plt.axis('off')
plt.show()

plt.imshow(c[0,1].numpy(), cmap='gray')
plt.title('Sobel Gy')
plt.axis('off')
plt.show()

plt.imshow(sobel_magnitude.squeeze().numpy(), cmap='gray')
plt.title('Sobel Edge Magnitude')
plt.axis('off')

plt.show()

