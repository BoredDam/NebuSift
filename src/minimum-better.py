import sys
import numpy as np
from utils.in_out import *
from scipy.ndimage import minimum_filter
from utils.constants import IMG_FOLDER_PATH


MIN_ARGV = 3


def _argv_unpack(min_argv):
    ARGV = sys.argv

    if len(ARGV) < MIN_ARGV:
        print(f'right usage: {ARGV[0]}, <file_name>, <filter size>')
        exit(1)

    return ARGV


def med_mad_correction(img_in, img_out):

    in_f = img_in.astype(np.float32)
    out_f = img_out.astype(np.float32)
    
    med_in = np.median(in_f, axis=(0, 1), keepdims=True)
    med_out = np.median(out_f, axis=(0, 1), keepdims=True)

    mad_in = np.median(np.abs(in_f - med_in), axis=(0, 1), keepdims=True)
    mad_out = np.median(np.abs(out_f - med_out), axis=(0, 1), keepdims=True)

    mad_out = np.maximum(mad_out, 1e-6) 
    gain = np.mean(mad_in / np.maximum(mad_out, 1e-6))

    corretta = (out_f - med_out) * gain + med_in
    corretta = np.clip(corretta, 0, 1)
    return corretta



def main():
    
    print('''
this code is part of a project known as "NebuSift".  
what im trying to achieve is a way do star-removal from Nebulosae images, 
without neural networks (tool as StarNet++ or StarNet2). lets pray for the best :'D
''')


    _ , file_name, w_size = _argv_unpack(MIN_ARGV)
    w_size = int(w_size)

    print(f'using window of size {w_size}')

    img_path = IMG_FOLDER_PATH + file_name
    arr = read_image_and_norm(img_path)

    h, w, _ = resolution_info(arr)
    print(f'image resolution:\nwidth = {w}, height = {h}')

    arr_as_img_show(arr, "input image")

    starless = minimum_filter(arr, size=(w_size, w_size, 1))

    star_mask = np.clip(arr - starless, 0.0, 1.0)

    starless_corrected = med_mad_correction(arr, starless) 

    arr_as_img_show(starless, "starless image - MINIMUM FILTER")
    arr_as_img_show(starless_corrected, "starless image - MINIMUM FILTER + CORRECTION")
    arr_as_img_show(star_mask, "star-mask - MINIMUM FILTER")


if __name__ == '__main__':
    main()