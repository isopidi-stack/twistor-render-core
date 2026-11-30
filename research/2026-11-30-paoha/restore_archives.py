"""PAOHA recovery only: authenticate archived evidence; never run project code.

From the research directory: python restore_archives.py --output recovered
In the complete local recovery bundle: python restore_archives.py --all
"""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parent


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git_blob(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_path(rel):
    p = PurePosixPath(rel)
    require(not p.is_absolute() and '..' not in p.parts and '\\' not in rel, 'unsafe path: ' + rel)
    return ROOT.joinpath(*p.parts)


def check_zip(data, rec):
    name = rec['name']
    require(len(data) == rec['bytes'] and sha256(data) == rec['sha256'], name + ': archive identity mismatch')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        require(len(names) == rec['members'] and len(names) == len(set(names)), name + ': member inventory mismatch')
        require(z.testzip() is None, name + ': CRC failure')
        manifest = z.read(rec['governing_manifest'])
        require(sha256(manifest) == rec['manifest_sha256'], name + ': manifest identity mismatch')
        count = 0
        for line in manifest.decode('utf-8-sig').splitlines():
            if not line.strip():
                continue
            digest, path = line.split(maxsplit=1)
            path = path.lstrip('*').strip().replace('\\', '/').removeprefix('./')
            require(sha256(z.read(path)) == digest.lower(), name + ': manifest member mismatch ' + path)
            count += 1
        require(count == rec['manifest_entries'], name + ': manifest count mismatch')
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='optional output directory for authenticated original ZIP bytes')
    parser.add_argument('--all', action='store_true', help='require all 45 originals (complete local bundle required)')
    args = parser.parse_args()
    records = json.loads((ROOT / 'ARCHIVE_INVENTORY.json').read_text(encoding='utf-8'))
    part_records = {r['name']: r for r in json.loads((ROOT / 'ARCHIVE_PARTS.json').read_text(encoding='utf-8'))}
    selected = records if args.all else [r for r in records if r['name'] in part_records]
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    total = 0
    for rec in selected:
        name = rec['name']
        require(Path(name).name == name, 'unsafe archive name')
        original = ROOT / 'archives' / name
        if original.is_file():
            data = original.read_bytes()
        else:
            plan = part_records[name]
            chunks = []
            for p in plan['parts']:
                b = checked_path(p['path']).read_bytes()
                require(len(b) == p['bytes'] and sha256(b) == p['sha256'] and git_blob(b) == p['git_blob'], 'part identity mismatch: ' + p['path'])
                chunks.append(b)
            data = b''.join(chunks)
            require(git_blob(data) == plan['git_blob'], name + ': reconstructed Git blob identity mismatch')
        total += check_zip(data, rec)
        if args.output:
            dest = args.output / name
            if dest.exists():
                require(sha256(dest.read_bytes()) == rec['sha256'], 'refusing to overwrite mismatched file: ' + str(dest))
            else:
                with dest.open('xb') as f:
                    f.write(data)
        print('OK', name, rec['sha256'])
    print(f'VERIFIED archives={len(selected)} manifest_entries={total} members={sum(r["members"] for r in selected)}')


if __name__ == '__main__':
    main()
