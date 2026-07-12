# Dota 2 Boot Breaker Bot

A simple script that automatically plays the **Boot Breaker** minigame in Dota 2. It works through screen capture and normal keyboard input, without injecting anything into the game.

## Requirements

* Windows 10 or 11
* Python 3.10+
* Dota 2 in fullscreen or borderless mode
* A 16:9 resolution

Before starting, open the Dota 2 console and enter:

```text
fps_max_ui 30
```

## Installation

Extract the archive, open a terminal in the project folder, and run:

```bat
pip install -r requirements.txt
```

## Launch

```bat
python boot_bot.py --monitor 1 --ui-fps 30 --capture-fps 60
```

If Dota 2 is running on another monitor, replace `--monitor 1` with the correct monitor number.

## Controls

* `F6` — start the run
* `F7` — pause or resume
* `F8` — stop the script

Press `F6` only once at the beginning. The bot starts each next level automatically. Press `F6` again only after a boot is lost and the minigame is ready to restart.

Do not use the `--debug` option while playing, because the debug window may take focus away from Dota 2.

## License

MIT