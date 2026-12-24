"""Build a local release archive for the default model and an optional base model."""

import argparse
import json
from datetime import date
from hashlib import sha256
from pathlib import Path
from subprocess import CalledProcessError, check_output
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from inkzi.catalog import DEFAULT, MODELS

REPO = Path(__file__).resolve().parents[1]


def release_date(value):
    try:
        if date.fromisoformat(value).isoformat() == value:
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use a valid date in YYYY-MM-DD format.")


def write_archive(output, members):
    with ZipFile(output, "w") as archive:
        for name, data in sorted(members.items()):
            archive.writestr(ZipInfo(f"{output.stem}/{name}"), data, compress_type=ZIP_DEFLATED)


def model_files(model_run, release):
    original_manifest = (model_run / "manifest.json").read_bytes()
    manifest = json.loads(original_manifest)
    complete = json.loads((model_run / "complete.json").read_bytes())
    epoch = complete["epoch"]
    if (manifest.get("format") != "inkzi-run-v1" or not complete["epoch_end"]
            or not 1 <= epoch <= len(manifest["epoch_steps"])
            or sha256(original_manifest).hexdigest() != complete["manifest_sha256"]):
        raise ValueError(f"Invalid completed model run: {model_run}")

    checkpoint = {"file": "model.pt", "sha256": complete["checkpoint_sha256"]}
    members = {}
    for entry in (manifest["codec"], manifest["text_condition"], manifest["writers"], checkpoint):
        name = entry["file"]
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"Expected an artifact filename in {model_run}: {name}")
        data = (model_run / name).read_bytes()
        if sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Artifact checksum does not match: {model_run / name}")
        members[name] = data

    manifest.pop("training_cache", None)
    settings = manifest["settings"]
    settings.pop("base", None)
    if "sampling_plan" in settings:
        settings["sampling_plan"].pop("path", None)
    if "experiment" in manifest:
        for key in ("holdouts", "real_provenance", "sampling_plan"):
            manifest["experiment"].pop(key, None)
    if "id" in release:
        key = release["id"]
        if json.loads(members[manifest["codec"]["file"]])["format"] != MODELS[key][1]:
            raise ValueError(f"Wrong codec for {key}")
        if epoch != len(manifest["epoch_steps"]) or complete["step"] != sum(manifest["epoch_steps"]):
            raise ValueError("Expected all epochs of the model")
        manifest["experiment"]["name"] = release["name"]
    manifest["release"] = release
    members["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    complete["manifest_sha256"] = sha256(members["manifest.json"]).hexdigest()
    members["complete.json"] = (json.dumps(complete, indent=2) + "\n").encode("utf-8")
    members["MODEL-NOTICE.md"] = (REPO / "docs/model-weights.md").read_bytes()
    for name in ("MakeMeAHanzi-LGPL.txt", "GPL-3.0.txt", "ArphicPL.txt", "PenGPT-Apache-2.0.txt"):
        members[f"licenses/{name}"] = (REPO / "docs" / "licenses" / name).read_bytes()

    return members, complete["checkpoint_sha256"], settings.get("base_checkpoint_sha256")


def package_model(model_run, output, release):
    members, checkpoint, parent = model_files(model_run, release)
    write_archive(output, members)
    return checkpoint, parent


def package_pair(runs, output, release):
    catalog = dict(format="inkzi-models-v1", default=DEFAULT, models={}, **release)
    members = {}
    for key, (name, _, _) in MODELS.items():
        info = dict(id=key, name=name, viewer_mode="segment",
                    postprocess="pengpt" if key == "clear" else "none", **release)
        files, checkpoint, _ = model_files(runs[key], info)
        for path, data in files.items():
            members[f"{key}/{path}"] = data
        catalog["models"][key] = {"name": name, "sha256": checkpoint}
    members["models.json"] = (json.dumps(catalog, ensure_ascii=False, indent=2) + "\n").encode()
    write_archive(output, members)


def build_release(version, model_run, *, model_mode="units", base_run=None, pair=None):
    source_commit = check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=REPO, text=True).strip()
    source_dirty = bool(check_output(["git", "status", "--porcelain"], cwd=REPO))
    release = {"version": version, "source_commit": source_commit, "source_dirty": source_dirty}
    destination = REPO / "out" / version / "release"
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as folder:
        working = Path(folder)
        model = working / f"model-{version}.zip"
        if pair:
            package_pair(pair, model, release)
        else:
            model_hash, model_parent = package_model(model_run, model, {**release, "viewer_mode": model_mode})
        archives = [model]
        if base_run is not None:
            base = working / f"model-base-{version}.zip"
            base_hash, _ = package_model(base_run, base, {**release, "viewer_mode": "units"})
            if model_hash == base_hash:
                raise ValueError("The base and default model weights are identical.")
            if model_parent and model_parent != base_hash:
                raise ValueError("The default model records a different base checkpoint.")
            archives.append(base)

        checksums = working / "SHA256SUMS.txt"
        lines = [f"{sha256(path.read_bytes()).hexdigest()}  {path.name}" for path in archives]
        checksums.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        return [path.replace(destination / path.name) for path in (*archives, checksums)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=release_date, help="Release version in YYYY-MM-DD format.")
    parser.add_argument("--clear-run", type=Path)
    parser.add_argument("--flow-run", type=Path)
    parser.add_argument("--model-run", type=Path, help="Completed directory for the default model.")
    parser.add_argument("--model-mode", choices=("units", "segment"), default="units",
                        help="Default viewer mode for the released model.")
    parser.add_argument("--base-run", type=Path, help="Optional completed base model directory.")
    args = parser.parse_args()
    pair = None
    if args.clear_run or args.flow_run:
        if not (args.clear_run and args.flow_run) or args.model_run or args.base_run:
            parser.error("Supply --clear-run and --flow-run together without --model-run or --base-run.")
        pair = {"clear": args.clear_run, "flow": args.flow_run}
    elif not args.model_run:
        parser.error("Supply --model-run or both named runs.")
    try:
        for artifact in build_release(args.version, args.model_run, model_mode=args.model_mode, base_run=args.base_run, pair=pair):
            print(artifact)
    except (OSError, ValueError, KeyError, CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
