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


def main():
    
    print('''
this code is part of a project known as "NebuSift".  
what im trying to achieve is a way do star-removal from Nebulosae images, 
without neural networks (tool as StarNet++ or StarNet2). lets pray for the best :'D

MINIMUM FILTER BASED
in this attempt we use a naive approach, by using the minimum filter, 
a order-statistic-based filter.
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

    arr_as_img_show(starless, "starless image - MINIMUM FILTER")
    arr_as_img_show(star_mask, "star-mask - MINIMUM FILTER")


if __name__ == '__main__':
    main()