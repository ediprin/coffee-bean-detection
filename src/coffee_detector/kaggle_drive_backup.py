"""Private Kaggle->Drive backup. Never store OAuth credentials in output or git."""
from pathlib import Path
import os, base64, shutil, subprocess, tempfile, json, hashlib, zipfile

DRIVE_ROOT = '1s1A401RqSNyj8vkHG2LbxlMYddDKeJ3f'
REMOTE = 'coffee:'
SECRET = 'COFFEE_RCLONE_CONFIG_B64'

def configure():
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret(SECRET)
    raw = base64.b64decode(token.strip(), validate=True)
    if b'[coffee]' not in raw or b'type = drive' not in raw:
        raise ValueError('Expected rclone remote named coffee, type drive')
    if not shutil.which('rclone'):
        subprocess.run(['apt-get','update','-qq'], check=True)
        subprocess.run(['apt-get','install','-y','-qq','rclone'], check=True)
    folder = Path(tempfile.mkdtemp(prefix='coffee-drive-auth-'))
    cfg = folder/'rclone.conf'
    cfg.touch(mode=0o600)
    cfg.write_bytes(raw)
    os.environ['COFFEE_RCLONE_CONFIG'] = str(cfg)
    # Read-only connectivity check; root override scopes all backup paths.
    command('lsf', REMOTE, '--max-depth','1', '--dirs-only', quiet=True)
    print('Private Google Drive connection verified; backup root: experiments', flush=True)

def command(*args, quiet=False, folder_id=DRIVE_ROOT):
    cfg = os.environ.get('COFFEE_RCLONE_CONFIG')
    if not cfg or not Path(cfg).is_file():
        raise RuntimeError('Configure the Kaggle Drive secret first')
    subprocess.run(['rclone','--config',cfg,'--drive-root-folder-id',folder_id,
                    '--retries','3','--low-level-retries','5',*map(str,args)],
                   check=True, stdout=subprocess.DEVNULL if quiet else None)

def remote_for(root):
    root=Path(root)
    if not root.name or root.name in ('.','..'):
        raise ValueError('Invalid run folder')
    return REMOTE+root.name

def backup_final(root):
    root=Path(root)
    if not root.is_dir() or not any(p.is_file() for p in root.rglob('*')):
        raise FileNotFoundError(f'No output to back up: {root}')
    command('copy',root,remote_for(root),'--checksum','--exclude','.active_run','--exclude','*.part','--exclude','*.tmp')
    command('check',root,remote_for(root),'--one-way','--exclude','.active_run','--exclude','*.part','--exclude','*.tmp')
    print('DRIVE BACKUP VERIFIED:',remote_for(root),flush=True)

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def backup_epoch(root, arm):
    root=Path(root)
    a=root/arm
    state=json.loads((a/'progress.json').read_text())
    if state['epoch'] % 5 and not state['training_complete']:
        return
    # One complete archive published at once. Callback runs synchronously
    # after the existing checkpoint/progress publisher, before next epoch.
    for stem in ('best','last'):
        if sha(a/'weights'/f'{stem}.pt') != state[f'{stem}_sha256']:
            raise RuntimeError('Checkpoint snapshot hash mismatch')
    files=['run_contract.json','progress.json','results.csv','weights/best.pt','weights/last.pt']
    with tempfile.TemporaryDirectory(prefix='coffee-epoch-backup-') as tmp:
        pack=Path(tmp)/'resume_snapshot.zip'
        with zipfile.ZipFile(pack,'w',zipfile.ZIP_STORED) as z:
            for name in files:
                z.write(a/name,arcname=f'{arm}/{name}')
        command('copyto',pack,remote_for(root)+'/resume_snapshot.zip','--checksum')
    print(f'DRIVE CHECKPOINT BACKUP: epoch {state["epoch"]}',flush=True)

def fetch_frecsa(destination, expected):
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    part=destination.with_suffix('.part')
    try:
        command('copyto',REMOTE+'auliya-official-fold-a-haar-mask2-frecsa-kaggle-screen-v1/HAAR_MASK2_FRECSA/weights/best.pt',part,'--checksum')
        if sha(part)!=expected:
            raise RuntimeError('Drive checkpoint SHA mismatch')
        part.replace(destination)
        return destination
    finally:
        part.unlink(missing_ok=True)
