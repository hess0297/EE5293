"""
File:     overnight_settings.py
Author:   Tim Hess
Class:    EE 5239 - Final Project
Date:     12/22/2026

Purpose:  Gets a Windows computer ready for a long run. It does not start the
          simulations.
          Before the run:
              python overnight_settings.py on
                  - turns off sleep and hibernate while plugged in
                  - closes OneDrive, so it can not lock the result files
                  - opens Windows Update, so you can pause it
          After the run:
              python overnight_settings.py off
                  - puts the old settings back and opens OneDrive
"""

import os
import re
import subprocess
import sys

# The old settings are saved here until they are put back.
SAVE_FILE = "old_power_settings.txt"

# Names that Windows uses for "sleep after" and "hibernate after".
SETTINGS = ["STANDBYIDLE", "HIBERNATEIDLE"]


def read_seconds(setting):
    """Returns the plugged in time of a setting, or -1 if there is none."""
    result = subprocess.run(["powercfg", "/query", "SCHEME_CURRENT",
                             "SUB_SLEEP", setting],
                            capture_output=True, text=True)

    # The last two numbers are the plugged in time and the battery time.
    numbers = re.findall("0x[0-9a-fA-F]+", result.stdout)
    seconds = -1
    if len(numbers) >= 2:
        seconds = int(numbers[-2], 16)
    return seconds


def write_seconds(setting, seconds):
    """Changes the plugged in time of a setting. 0 means never."""
    subprocess.run(["powercfg", "/setacvalueindex", "SCHEME_CURRENT",
                    "SUB_SLEEP", setting, str(seconds)])
    subprocess.run(["powercfg", "/setactive", "SCHEME_CURRENT"])


def find_onedrive():
    """Returns where OneDrive is installed, or "" if it is not found."""
    folders = [os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft",
                            "OneDrive"),
               os.path.join(os.environ.get("PROGRAMFILES", ""),
                            "Microsoft OneDrive")]
    location = ""
    for folder in folders:
        filename = os.path.join(folder, "OneDrive.exe")
        if location == "" and os.path.exists(filename):
            location = filename
    return location


def turn_on():
    """Sets the computer up for the night."""
    # Do not save again if it is already on, or the old times are lost.
    if not os.path.exists(SAVE_FILE):
        with open(SAVE_FILE, "w") as outfile:
            for setting in SETTINGS:
                outfile.write(setting + " " + str(read_seconds(setting))
                              + "\n")

    for setting in SETTINGS:
        if read_seconds(setting) > 0:
            write_seconds(setting, 0)

    if read_seconds("STANDBYIDLE") == 0:
        print("OK     Sleep is off while the computer is plugged in.")
    else:
        print("ERROR  Sleep is still on. Turn it off in Settings > System > "
              "Power.")

    onedrive = find_onedrive()
    if onedrive != "":
        subprocess.run([onedrive, "/shutdown"])
        print("OK     OneDrive is closed.")

    os.startfile("ms-settings:windowsupdate")
    print("TO DO  Click \"Pause for 1 week\" in the window that opened.")
    print("TO DO  Plug in the computer. Leave the lid open on a laptop.")
    print("TO DO  Start the simulations. Do not click inside their window,")
    print("       because that can pause them.")
    print("After the run: python overnight_settings.py off")


def turn_off():
    """Puts the old settings back."""
    if os.path.exists(SAVE_FILE):
        with open(SAVE_FILE) as infile:
            for line in infile:
                setting, seconds = line.split()
                if int(seconds) >= 0:
                    write_seconds(setting, int(seconds))
        os.remove(SAVE_FILE)
        print("OK     The old sleep settings are back.")
    else:
        print("There are no saved settings to put back.")

    onedrive = find_onedrive()
    if onedrive != "":
        subprocess.Popen([onedrive, "/background"])
        print("OK     OneDrive is open.")


if sys.platform != "win32":
    sys.exit("ERROR: This script only works on Windows.")

if len(sys.argv) == 2 and sys.argv[1] == "on":
    turn_on()
elif len(sys.argv) == 2 and sys.argv[1] == "off":
    turn_off()
else:
    print("Use: python overnight_settings.py on")
    print("or:  python overnight_settings.py off")
