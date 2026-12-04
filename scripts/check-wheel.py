"""Check the built wheel carries the documented project license and jieba dependency."""

from argparse import ArgumentParser
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default=Path("dist"), type=Path)
    args = parser.parse_args()
    wheels = list(args.directory.glob("*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected one wheel in {args.directory}")
    with ZipFile(wheels[0]) as wheel:
        path = next(
            name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = BytesParser().parsebytes(wheel.read(path))
        expression = metadata.get("License-Expression") or metadata.get("License")
        if expression != "Apache-2.0":
            raise SystemExit("wheel must declare Apache-2.0")
        for name in ("LICENSE", "NOTICE"):
            required = path.replace("METADATA", f"licenses/{name}")
            if required not in wheel.namelist():
                raise SystemExit(f"wheel missing {name}")
        requirements = [
            Requirement(dep) for dep in metadata.get_all("Requires-Dist", [])
        ]
        if not any(
            dep.name.lower() == "jieba" and str(dep.specifier) == "==0.42.1"
            for dep in requirements
        ):
            raise SystemExit("wheel missing tokenizer dependency")


if __name__ == "__main__":
    main()
