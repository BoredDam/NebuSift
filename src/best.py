import sys
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.morphology import disk, dilation

from utils.in_out import *
from utils.fast_inpaint import fast_vectorized_inpaint
from utils.constants import IMG_FOLDER_PATH


MIN_ARGV = 6


def _argv_unpack(min_argv):
    ARGV = sys.argv

    if len(ARGV) < MIN_ARGV:
        print(f'right usage: {ARGV[0]}, <file_name>, <gaussian_sigma>, <threshold_multiplier>, <halo_radius>, <show_intermediate_steps>')
        exit(1)

    return ARGV


def remove_stars_fast(arr, star_sigma=3.0, threshold_std=4.5, halo_radius=4, show_steps=False):
    lum = np.mean(arr, axis=-1)

    gauss = gaussian_filter(lum, sigma=star_sigma)
    if show_steps:
        arr_as_img_show(gauss, "gaussian")

    high_pass = lum - gauss
    
    if show_steps:
        arr_as_img_show(high_pass, "high_pass")

    # median absolute deviation thresholding to isolate 
    # stars in a binary mask + dilation 
    med = np.median(high_pass) # median is the "valore del fondo cielo"
    print(f"med = {med}")
    mad = np.median(np.abs(high_pass - med)) * np.float32(1.4826)
    star_cores = high_pass > (med + threshold_std * mad)
    if show_steps:
        arr_as_img_show(star_cores, "star_cores")

    bin_star_mask = dilation(star_cores, disk(halo_radius))

    if show_steps:
        arr_as_img_show(bin_star_mask)

    # 3. single-pass vectorized fill
    starless = fast_vectorized_inpaint(arr, bin_star_mask, smooth_sigma=max(1.5, halo_radius * 0.5))

    return starless


def main():
    
    print('''
this code is part of a project known as "NebuSift".  
what im trying to achieve is a way do star-removal from Nebulae images, 
without neural networks (tool as StarNet++ or StarNet2). lets pray for the best :'D

DIFFERENCE OF GAUSSIAN -> INPAINTING
''')


    _ , file_name, gaussian_sigma, threshold_mul, halo_rad, show_steps = _argv_unpack(MIN_ARGV)

    gaussian_sigma, threshold_mul, halo_rad = float(gaussian_sigma), float(threshold_mul), float(halo_rad)
    show_steps = show_steps == "True"

    img_path = IMG_FOLDER_PATH + file_name
    arr = read_image_and_norm(img_path)

    h, w, _ = resolution_info(arr)
    print(f'image resolution:\nwidth = {w}, height = {h}')

    arr_as_img_show(arr, "input image")
    
    starless = remove_stars_fast(arr, gaussian_sigma, threshold_mul, halo_rad, show_steps)
    star_mask = np.clip(arr - starless, 0.0, 1.0)
    
    arr_as_img_show(starless, "starless image")
    arr_as_img_show(star_mask, "star-mask")


if __name__ == '__main__':
    main()