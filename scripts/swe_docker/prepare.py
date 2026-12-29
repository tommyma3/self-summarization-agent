"""Generate a trusted image allowlist, or build the two RECAP-specific images."""
import json
from pathlib import Path
import re
import subprocess
import sys

# Match the preparation in the pinned RECAP build_e2b_templates.py. All network
# access for pydicom happens during preparation, never during an episode.
SPECIAL = {
    "jyangballin/swesmith.x86_64.pandas-dev_1776_pandas.95280573":
        "import pandas; print(pandas.__version__)",
    "jyangballin/swesmith.x86_64.pydicom_1776_pydicom.7d361b3d":
        "import shutil; from pathlib import Path; "
        "from pydicom.data.download import data_path_with_download; "
        "from pydicom.data.data_manager import DATA_ROOT; "
        'name="MR-SIEMENS-DICOM-WithOverlays.dcm"; '
        'shutil.copyfile(data_path_with_download(name), Path(DATA_ROOT)/"test_files"/name)',
}


def manifest(tasks):
    images = sorted({json.loads(line)["image_name"] for line in tasks if line.strip()})
    if not images or not all(re.fullmatch(r"jyangballin/swesmith\.x86_64\.[a-z0-9_.-]+\.[a-f0-9]{8}", i)
                             for i in images):
        raise ValueError("Expected SWE-Smith x86_64 repository images")
    return {image: image.replace("jyangballin/", "swe-local/") + ":recap-v1" if image in SPECIAL else image
            for image in images}


def prepare():
    images = json.loads(Path(__file__).with_name("images.json").read_text())
    for image, code in SPECIAL.items():
        if image not in images:
            continue
        dockerfile = f"""FROM {image}
USER root
WORKDIR /testbed
RUN export PATH=/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:$PATH \\
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 && \\
    git checkout --detach "$(git rev-list --max-parents=0 HEAD)" && python -c '{code}'
"""
        subprocess.run(["docker", "build", "-t", images[image], "-"], input=dockerfile, text=True, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--build"]:
        prepare()
    else:
        print(json.dumps(manifest(sys.stdin), indent=2))
