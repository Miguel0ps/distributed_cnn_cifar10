#!/usr/bin/env python3
"""
Simple script to display the training curves plot
"""
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

def main():
    plot_file = 'training_curves.png'

    if os.path.exists(plot_file):
        print(f"Displaying {plot_file}")
        img = mpimg.imread(plot_file)
        plt.figure(figsize=(12, 5))
        plt.imshow(img)
        plt.axis('off')
        plt.show()
    else:
        print(f"Plot file '{plot_file}' not found. Run training first.")

if __name__ == "__main__":
    main()