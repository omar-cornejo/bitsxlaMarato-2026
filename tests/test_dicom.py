import numpy as np

from muscledecode.dicomio.reader import read_slice
from muscledecode.synthetic.dicom import phantom_to_dicom_bytes
from muscledecode.synthetic.phantom import make_phantom


def test_roundtrip_read_only(tmp_path):
    ph = make_phantom(1)
    p = tmp_path / "syn.dcm"
    p.write_bytes(phantom_to_dicom_bytes(ph))
    p.chmod(0o444)
    sl = read_slice(p)
    assert sl.image.shape == ph.image.shape
    assert np.abs(sl.image - np.round(ph.image)).max() <= 1
    assert sl.spacing == ph.spacing
    assert sl.burned_in_annotation == "NO"
