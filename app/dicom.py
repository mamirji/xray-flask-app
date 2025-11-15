import pydicom
import numpy as np
from PIL import Image


def load_dicom_image(path):
    ds = pydicom.dcmread(path)

    # Remove identifying metadata
    ds.PatientName = ""
    ds.PatientID = ""
    ds.remove_private_tags()

    img = ds.pixel_array.astype(float)
    img = (img / img.max()) * 255
    img = Image.fromarray(img.astype("uint8")).convert("L")
    return img
