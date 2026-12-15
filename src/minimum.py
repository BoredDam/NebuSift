import sys
import numpy as np
from utils.in_out import *
from scipy.ndimage import minimum_filter


MIN_ARGV = 3

IMG_FOLDER_PATH = "./assets/"

def _argv_unpack(min_argv):
    ARGV = sys.argv

    if len(ARGV) < MIN_ARGV:
        print(f'right usage: {ARGV[0]}, <file_name>, <filter size>')
        exit(1)

    return ARGV


def main():
    
    _ , file_name, w_size = argv_unpack(MIN_ARGV)
    w_size = int(w_size)

    print(f'using window of size {w_size}')

    img_path = IMG_FOLDER_PATH + file_name
    arr = read_image_and_norm(img_path)

    h, w, _ = resolution_info(arr)
    print(f'image resolution:\nwidth = {w}, height = {h}')

    arr_as_img_show(arr, "input image")

    out_arr = minimum_filter(arr, size=(w_size, w_size, 1))

    arr_as_img_show(out_arr, "output image - MINIMUM FILTER")

if __name__ == '__main__':
    main()

