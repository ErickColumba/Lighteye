import cv2
import numpy as np
import piexif
import pytest

from app.core.color import linear_to_srgb
from app.core.exporter import ExportOptions, default_output_path, export_image
from app.core.loader import load_image, make_preview
from app.core.pipeline import process
from app.core.settings import Settings


@pytest.fixture
def photo(tmp_path):
    """JPG de 1200×800 con EXIF (cámara, fecha y orientación 1)."""
    y, x = np.mgrid[0:800, 0:1200].astype(np.float32)
    bgr = np.stack([x / 1200, y / 800, (x + y) / 2000], axis=2) * 255
    path = tmp_path / "foto.jpg"
    cv2.imencode(".jpg", bgr.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 98])[1].tofile(path)
    exif = piexif.dump({
        "0th": {piexif.ImageIFD.Make: b"Lighteye Cam", piexif.ImageIFD.Orientation: 1},
        "Exif": {piexif.ExifIFD.DateTimeOriginal: b"2026:10:07 12:00:00"},
    })
    piexif.insert(exif, str(path))
    return path


SETTINGS = Settings({"exposure": 0.5, "contrast": 20, "saturation": 15, "rotate": 1,
                     "crop": [0.1, 0.1, 0.8, 0.8], "vignette": -20})


@pytest.mark.parametrize("fmt,dtype", [("jpeg", np.uint8), ("png8", np.uint8),
                                       ("png16", np.uint16), ("tiff16", np.uint16)])
def test_export_formats_and_bit_depth(tmp_path, photo, fmt, dtype):
    loaded = load_image(photo)
    options = ExportOptions(fmt)
    out = export_image(photo, loaded.image, SETTINGS, tmp_path / f"out{options.extension}", options)
    img = cv2.imdecode(np.fromfile(out, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img.dtype == dtype
    # Girada 90° y recortada al 80 %: de 1200×800 a 640×960.
    assert img.shape[:2] == (960, 640)
    assert not (tmp_path / f"out{options.extension}.part").exists()


def test_export_matches_preview(tmp_path, photo):
    """Lo exportado, reducido, debe verse como la vista previa."""
    loaded = load_image(photo)
    s = Settings({"exposure": 0.3, "highlights": -30, "clarity": 25, "vibrance": 20})
    out = export_image(photo, loaded.image, s, tmp_path / "o.png", ExportOptions("png16"))
    exported = cv2.cvtColor(cv2.imdecode(np.fromfile(out, np.uint8), cv2.IMREAD_UNCHANGED),
                            cv2.COLOR_BGR2RGB).astype(np.float32) / 65535
    preview = linear_to_srgb(process(make_preview(loaded.image, 600), s))
    exported_small = cv2.resize(exported, preview.shape[1::-1], interpolation=cv2.INTER_AREA)
    assert np.abs(exported_small - preview).mean() < 0.01


def test_exif_is_kept_and_fixed(tmp_path, photo):
    loaded = load_image(photo)
    for fmt in ("jpeg", "png8"):
        opts = ExportOptions(fmt)
        out = export_image(photo, loaded.image, SETTINGS, tmp_path / f"e{opts.extension}", opts)
        exif = piexif.load(str(out)) if fmt == "jpeg" else _png_exif(out)
        assert exif["0th"][piexif.ImageIFD.Make] == b"Lighteye Cam"
        assert exif["Exif"][piexif.ExifIFD.DateTimeOriginal] == b"2026:10:07 12:00:00"
        assert exif["0th"][piexif.ImageIFD.Orientation] == 1
        assert exif["Exif"][piexif.ExifIFD.PixelXDimension] == 640


def _png_exif(path):
    data = path.read_bytes()
    i = data.index(b"eXIf")
    length = int.from_bytes(data[i - 4:i], "big")
    return piexif.load(b"Exif\x00\x00" + data[i + 4:i + 4 + length])


def test_resize_and_progress(tmp_path, photo):
    loaded = load_image(photo)
    steps = []
    out = export_image(photo, loaded.image, Settings({"exposure": 1}), tmp_path / "s.jpg",
                       ExportOptions("jpeg", long_side=300), progress=steps.append)
    img = cv2.imdecode(np.fromfile(out, np.uint8), cv2.IMREAD_COLOR)
    assert max(img.shape[:2]) == 300
    assert steps[-1] == 1.0 and steps == sorted(steps)


def test_cancel_leaves_no_file(tmp_path, photo):
    loaded = load_image(photo)

    def cancel(_):
        raise InterruptedError

    with pytest.raises(InterruptedError):
        export_image(photo, loaded.image, SETTINGS, tmp_path / "c.jpg", ExportOptions(), cancel)
    assert list(tmp_path.glob("c.jpg*")) == []


def test_default_output_path(photo):
    assert default_output_path(photo, ExportOptions("tiff16")).name == "foto_lighteye.tif"


def test_export_many_uses_each_sidecar_and_never_overwrites(tmp_path):
    from app.core.exporter import export_many
    from app.core.settings import save_sidecar

    folder = tmp_path / "fotos"
    folder.mkdir()
    paths = []
    for i, value in enumerate((60, 120, 180)):
        p = folder / f"f{i}.jpg"
        cv2.imencode(".jpg", np.full((60, 90, 3), value, np.uint8))[1].tofile(p)
        paths.append(p)
    save_sidecar(paths[1], Settings({"rotate": 1}))
    (folder / "rota.jpg").write_bytes(b"no es una imagen")
    out = tmp_path / "salida"
    out.mkdir()
    (out / "f0_lighteye.jpg").write_bytes(b"export anterior")

    seen = []
    errors = export_many(paths + [folder / "rota.jpg"], out, ExportOptions("jpeg"),
                         lambda f, i, p: seen.append(f))
    assert [e[0].name for e in errors] == ["rota.jpg"]
    names = sorted(p.name for p in out.iterdir())
    assert names == ["f0_lighteye.jpg", "f0_lighteye_2.jpg", "f1_lighteye.jpg", "f2_lighteye.jpg"]
    assert (out / "f0_lighteye.jpg").read_bytes() == b"export anterior"
    rotated = cv2.imread(str(out / "f1_lighteye.jpg"))
    assert rotated.shape[:2] == (90, 60)
    assert seen == sorted(seen) and seen[-1] == 1.0


def test_fast_output_conversion_matches_exact_formula():
    from app.core.exporter import to_output_bits
    x = np.concatenate([np.linspace(0, 0.01, 5000), np.linspace(0, 1, 5000)]).astype(np.float32)
    exact16 = np.round(linear_to_srgb(x) * 65535)
    assert np.abs(to_output_bits(x, 16).astype(np.int64) - exact16).max() <= 1
    exact8 = np.round(linear_to_srgb(x) * 255)
    assert np.abs(to_output_bits(x, 8).astype(np.int64) - exact8).max() <= 1


def _batch_folder(tmp_path):
    folder = tmp_path / "fotos"
    folder.mkdir()
    paths = []
    for i in range(2):
        p = folder / f"f{i}.jpg"
        cv2.imencode(".jpg", np.full((40, 60, 3), 100, np.uint8))[1].tofile(p)
        paths.append(p)
    out = tmp_path / "salida"
    out.mkdir()
    (out / "f0_lighteye.jpg").write_bytes(b"export anterior")
    return paths, out


def test_export_many_skip_existing(tmp_path):
    from app.core.exporter import existing_outputs, export_many

    paths, out = _batch_folder(tmp_path)
    assert existing_outputs(paths, out, ExportOptions("jpeg")) == [paths[0]]
    assert export_many(paths, out, ExportOptions("jpeg"), if_exists="skip") == []
    assert sorted(p.name for p in out.iterdir()) == ["f0_lighteye.jpg", "f1_lighteye.jpg"]
    assert (out / "f0_lighteye.jpg").read_bytes() == b"export anterior"


def test_export_many_overwrite_existing(tmp_path):
    from app.core.exporter import export_many

    paths, out = _batch_folder(tmp_path)
    assert export_many(paths, out, ExportOptions("jpeg"), if_exists="overwrite") == []
    assert sorted(p.name for p in out.iterdir()) == ["f0_lighteye.jpg", "f1_lighteye.jpg"]
    assert cv2.imread(str(out / "f0_lighteye.jpg")) is not None  # reemplazada por la foto nueva


def test_export_many_never_overwrites_a_source_photo(tmp_path):
    """Si una de las fotos a exportar es una exportación anterior, no se pisa."""
    from app.core.exporter import export_many

    paths, _ = _batch_folder(tmp_path)
    folder = paths[0].parent
    previous = folder / "f0_lighteye.jpg"
    cv2.imencode(".jpg", np.full((40, 60, 3), 30, np.uint8))[1].tofile(previous)
    before = previous.read_bytes()
    export_many([paths[0], previous], folder, ExportOptions("jpeg"), if_exists="overwrite")
    assert previous.read_bytes() == before
    assert (folder / "f0_lighteye_2.jpg").exists()
