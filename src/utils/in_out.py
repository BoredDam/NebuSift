from PIL import Image
import matplotlib.pyplot as plt
import numpy as np


def read_image_and_norm(path:str):
    # TODO aggiungere tutto ciò che è utile per verificare se il path è un buon path
    img = Image.open(f'{path}')
    if img is None:
        exit(1)
    arr = np.asarray(img, dtype=np.float32) / 255
    return arr


def read_image(path:str):
    # TODO aggiungere tutto ciò che è utile per verificare se il path è un buon path
    img = np.arrayImage.open(f'{path}')

    if img is None:
        exit(1)

    return arr


def arr_to_img(arr, title=None):
    if arr is None:
        print('no image was provided')
        return 
    return Image.fromarray(np.uint8(arr * 255))


def arr_as_img_show(arr, title=None):
    img = arr_to_img(arr, title)
    if img is None:
        return
    img.show()
    return img
    

def resolution_info(arr):
    return arr.shape