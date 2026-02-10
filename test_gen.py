import os
import subprocess
import sys


def main():
    cmd = [
        sys.executable,
        "generate.py",
        "--task",
        "t2v-1.3B",
        "--size",
        "832*480",
        "--frame_num",
        "5",
        "--sample_steps",
        "5",
        "--ckpt_dir",
        "./Wan2.1-T2V-1.3B",
        "--prompt",
        "A high-tech cyberpunk city in the rain, cinematic lighting, 4k",
        "--save_file",
        "smoke_t2v_1.3B_832x480_s5_f5_auto.mp4",
    ]
    env = os.environ.copy()
    env.setdefault("WAN_ATTENTION_BACKEND", "auto")
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
