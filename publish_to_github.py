import argparse
import fnmatch
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path


REPO_DEFAULT = "https://github.com/gg123654/FTDCA-Net-YOLOv12-NEUDET-FFTF_Block-DCA_Module-and-TDC_Loss.git"


def run(cmd, cwd=None):
    # Show the command for transparency/debugging.
    print(f"[cmd] {cmd}")
    p = subprocess.run(cmd, cwd=cwd, shell=False, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed with code {p.returncode}: {cmd}")


def ensure_git_available():
    try:
        run(["git", "--version"])
    except Exception as e:
        raise RuntimeError(
            "git is not available. Please install Git for Windows and ensure `git` is in PATH."
        ) from e


def should_skip_rel(rel: str, skip_large: bool) -> bool:
    # Skip git metadata always.
    if rel.startswith(".git/") or rel == ".git":
        return True

    # Always skip common model/weight artifacts to avoid GitHub size limits.
    always_skip_globs = [
        "*.pt",
        "*.pth",
        "*.onnx",
        "*.engine",
        "*.tflite",
    ]
    for g in always_skip_globs:
        if fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(Path(rel).name, g):
            return True

    if not skip_large:
        return False

    # Training artifacts / common large folders (optional).
    skip_dirs = {
        "runs",
        "__pycache__",
        ".venv",
        "venv",
        ".idea",
    }
    parts = Path(rel).parts
    if parts and parts[0] in skip_dirs:
        return True

    # Additional large archives (optional).
    optional_skip_globs = ["*.zip"]
    for g in optional_skip_globs:
        if fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(Path(rel).name, g):
            return True

    return False


def copy_tree(src: Path, dst: Path, skip_large: bool):
    src = src.resolve()
    dst = dst.resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source directory not found: {src}")

    # Copy files and folders, overwriting existing files.
    for root, dirs, files in os.walk(src):
        root_path = Path(root)
        rel_root = root_path.relative_to(src)

        # Filter dirs in-place to avoid descending.
        dirs_copy = list(dirs)
        for d in dirs_copy:
            rel_dir = str(rel_root / d).replace("\\", "/")
            if should_skip_rel(rel_dir + "/", skip_large):
                dirs.remove(d)

        # Create destination directories.
        target_dir = dst / rel_root
        target_dir.mkdir(parents=True, exist_ok=True)

        for f in files:
            rel_file = str(rel_root / f).replace("\\", "/")
            if should_skip_rel(rel_file, skip_large):
                continue
            src_file = root_path / f
            dst_file = target_dir / f
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)


def wipe_destination_except_git(dst_repo_dir: Path):
    # Remove everything except the .git folder.
    for item in dst_repo_dir.iterdir():
        if item.name == ".git":
            continue
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            try:
                item.unlink()
            except FileNotFoundError:
                pass


def main():
    parser = argparse.ArgumentParser(
        description="Publish local YOLOv12-NEUDET project files to a GitHub repo (clone -> copy -> commit -> push)."
    )
    parser.add_argument(
        "--source-root",
        default=r"D:\55555555555555555555555555555555\5555555555555555555555555555555\555555555-77",
        help="Parent folder ( ...\\555...-77 ).",
    )
    parser.add_argument(
        "--source-subdir",
        default="yolov12-main - 2",
        help="Subfolder inside source-root to copy into repo root (default: yolov12-main - 2).",
    )
    parser.add_argument("--repo-url", default=REPO_DEFAULT, help="GitHub repository URL.")
    parser.add_argument("--branch", default="main", help="Target branch name.")
    parser.add_argument("--mirror", action="store_true", help="Mirror mode: wipe repo files before copying.")
    parser.add_argument("--skip-large", action="store_true", help="Skip large training/model artifacts.")
    parser.add_argument(
        "--git-user-name",
        default=None,
        help="git user.name to use for commit (if not set globally).",
    )
    parser.add_argument(
        "--git-user-email",
        default=None,
        help="git user.email to use for commit (if not set globally).",
    )
    parser.add_argument(
        "--git-author-name",
        default="FTDCA-Net Publisher",
        help="Fallback git author name if user.name is not configured.",
    )
    parser.add_argument(
        "--git-author-email",
        default="noreply@users.noreply.github.com",
        help="Fallback git author email if user.email is not configured.",
    )
    parser.add_argument(
        "--git-ssl-version",
        default="tlsv1.2",
        help="Force TLS version for HTTPS clone/push on Windows (e.g., tlsv1.2).",
    )
    parser.add_argument(
        "--clone-retries",
        type=int,
        default=5,
        help="Retry count for git clone on transient network/TLS errors.",
    )
    parser.add_argument(
        "--clone-retry-delay-sec",
        type=int,
        default=5,
        help="Delay (seconds) between clone retries.",
    )

    args = parser.parse_args()

    ensure_git_available()

    source_root = Path(args.source_root)
    source_subdir = args.source_subdir.strip()
    src_dir = source_root if source_subdir == "" else (source_root / source_subdir)
    if not src_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    repo_url = args.repo_url
    branch = args.branch

    temp_dir = Path(tempfile.gettempdir()) / f"ftdca-publish-{uuid.uuid4().hex}"
    temp_dir.mkdir(parents=True, exist_ok=True)
    try:
        clone_dir = temp_dir / "repo"
        print(f"[info] Source: {src_dir}")
        print(f"[info] Clone:  {clone_dir}")
        print(f"[info] Repo:   {repo_url}")
        print(f"[info] Branch: {branch}")

        # Clone with retries: schannel/TLS handshake failures are often transient.
        last_err = None
        for attempt in range(1, max(1, args.clone_retries) + 1):
            try:
                if clone_dir.exists():
                    shutil.rmtree(clone_dir, ignore_errors=True)
                run([
                    "git",
                    "-c",
                    f"http.sslVersion={args.git_ssl_version}",
                    "clone",
                    "--depth",
                    "1",
                    repo_url,
                    str(clone_dir),
                ])
                last_err = None
                break
            except RuntimeError as e:
                last_err = e
                msg = str(e).lower()
                # Only retry on likely transient TLS/network failures.
                if ("schannel" in msg) or ("tls" in msg) or ("handshake" in msg):
                    if attempt < args.clone_retries:
                        print(f"[warn] clone failed (attempt {attempt}/{args.clone_retries}); retrying after delay...")
                        import time

                        time.sleep(max(1, args.clone_retry_delay_sec))
                        continue
                raise
        if last_err is not None:
            raise last_err
        run(["git", "-C", str(clone_dir), "checkout", "-B", branch])

        if args.mirror:
            wipe_destination_except_git(clone_dir)

        copy_tree(src_dir, clone_dir, skip_large=args.skip_large)

        run(["git", "-C", str(clone_dir), "add", "-A"])

        # Check if there are changes to commit.
        # (Using `git diff --cached --quiet` exit code: 0 => no diff)
        p = subprocess.run(
            ["git", "-C", str(clone_dir), "diff", "--cached", "--quiet"],
            shell=False,
            text=True,
        )
        if p.returncode == 0:
            print("[info] No changes to commit.")
            return

        # Ensure author identity exists in this temp clone.
        # Without user.name/user.email, `git commit` fails and the script never pushes.
        def get_git_config(key: str) -> str:
            cfg = subprocess.run(
                ["git", "-C", str(clone_dir), "config", "--get", key],
                shell=False,
                text=True,
                capture_output=True,
            )
            if cfg.returncode != 0:
                return ""
            return (cfg.stdout or "").strip()

        user_name = get_git_config("user.name")
        user_email = get_git_config("user.email")

        if not user_name:
            user_name = args.git_user_name or args.git_author_name
            run(["git", "-C", str(clone_dir), "config", "user.name", user_name])

        if not user_email:
            user_email = args.git_user_email or args.git_author_email
            run(["git", "-C", str(clone_dir), "config", "user.email", user_email])

        commit_msg = f"Update YOLOv12-NEUDET code ({__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')})"
        run(["git", "-C", str(clone_dir), "commit", "-m", commit_msg])
        run([
            "git",
            "-c",
            f"http.sslVersion={args.git_ssl_version}",
            "-C",
            str(clone_dir),
            "push",
            "-u",
            "origin",
            branch,
        ])
        print("[done] Push complete.")
    finally:
        print("[info] Cleaning temp directory...")
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

