"""Wrap a synthetic phantom as a DICOM file (no patient information)."""
from __future__ import annotations

import io

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from muscledecode.synthetic.phantom import Phantom


def phantom_to_dicom_bytes(ph: Phantom, study_uid: str | None = None, series_uid: str | None = None,
                           z: float = 0.0, description: str = "SYNTHETIC T1 AX THIGH") -> bytes:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.PatientName = "SYNTHETIC^PHANTOM"
    ds.PatientID = f"SYN{ph.meta.get('seed', 0):05d}"
    ds.SeriesDescription = description
    ds.StudyInstanceUID = study_uid or generate_uid()
    ds.SeriesInstanceUID = series_uid or generate_uid()
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.BurnedInAnnotation = "NO"
    ds.ImagePositionPatient = [0.0, 0.0, float(z)]
    ds.PixelSpacing = [ph.spacing[0], ph.spacing[1]]
    ds.Rows, ds.Columns = ph.image.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope = 1
    ds.RescaleIntercept = 0
    ds.PixelData = np.clip(ph.image, 0, 65535).astype(np.uint16).tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()
