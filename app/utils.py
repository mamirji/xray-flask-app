import os
from werkzeug.utils import secure_filename

ALLOWED_EXT = {"png", "jpg", "jpeg", "dcm"}


def allowed_file(filename):
    ext = filename.rsplit(".", 1)[-1].lower()
    return ext in ALLOWED_EXT


def save_file_securely(file, upload_folder):
    filename = secure_filename(file.filename)
    path = os.path.join(upload_folder, filename)
    file.save(path)
    return path
