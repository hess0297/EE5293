"""
File:     run_overnight.py
Author:   Tim Hess
Class:    EE 5239 - Final Project
Date:     12/22/2026

Purpose:  Runs the simulations overnight on Windows without interruptions:
              - keeps the computer awake (the screen can still turn off)
              - closes OneDrive, so it can not lock the result files
              - stops a click in this window from pausing the program
              - moves old results to a backup folder
              - saves everything the program prints in results/run_log.txt
          The computer can sleep again when the program finishes. If you close
          this window early, open OneDrive yourself. If the simulations are
          already running, this only keeps the computer awake until they
          finish.
          Build Release | x64 in Visual Studio first. Then run it from the
          project folder:
              python run_overnight.py
"""

import ctypes
import glob
import os
import shutil
import subprocess
import sys
import time

PROGRAM_NAME = "CFD_GPU_FineGrid.exe"
PROGRAM = os.path.join("bin", "Release", PROGRAM_NAME)

# Numbers from the Windows documentation.
KEEP_SETTING = 0x80000000       # ES_CONTINUOUS
STAY_AWAKE = 0x00000001         # ES_SYSTEM_REQUIRED
KEYBOARD_INPUT = -10            # STD_INPUT_HANDLE
QUICK_EDIT = 0x0040             # a click in the window pauses the program
EXTENDED_FLAGS = 0x0080         # needed to change QUICK_EDIT


class PowerStatus(ctypes.Structure):
    """The battery information that Windows fills in."""
    _fields_ = [("plugged_in", ctypes.c_ubyte),
                ("battery_flag", ctypes.c_ubyte),
                ("battery_percent", ctypes.c_ubyte),
                ("saver", ctypes.c_ubyte),
                ("seconds_left", ctypes.c_uint32),
                ("seconds_full", ctypes.c_uint32)]


def is_running(name):
    """Returns True if a program with this name is open."""
    result = subprocess.run(["tasklist", "/FI", "IMAGENAME eq " + name],
                            capture_output=True, text=True)
    return name.lower() in result.stdout.lower()


def is_plugged_in():
    """Returns True unless the computer is using its battery."""
    status = PowerStatus()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    return status.plugged_in != 0


def set_awake(is_awake):
    """Keeps the computer awake, or lets it sleep again."""
    flags = KEEP_SETTING
    if is_awake:
        flags = KEEP_SETTING | STAY_AWAKE
    function = ctypes.windll.kernel32.SetThreadExecutionState
    function.argtypes = [ctypes.c_uint32]
    function.restype = ctypes.c_uint32
    return function(flags) != 0


def turn_off_quick_edit():
    """Stops a click in this window from pausing the program."""
    kernel = ctypes.windll.kernel32
    kernel.GetStdHandle.restype = ctypes.c_void_p
    window = ctypes.c_void_p(kernel.GetStdHandle(KEYBOARD_INPUT))
    mode = ctypes.c_uint32()
    if kernel.GetConsoleMode(window, ctypes.byref(mode)):
        new_mode = (mode.value | EXTENDED_FLAGS) & ~QUICK_EDIT
        kernel.SetConsoleMode(window, ctypes.c_uint32(new_mode))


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


def check_program():
    """Ends the script if the program is missing or older than the code."""
    if not os.path.exists(PROGRAM):
        sys.exit("ERROR: Cannot find " + PROGRAM + ". Build Release | x64 "
                 "first, and run this from the project folder.")

    newest = 0
    for filename in glob.glob("*.cpp") + glob.glob("*.h"):
        newest = max(newest, os.path.getmtime(filename))
    if os.path.getmtime(PROGRAM) < newest:
        sys.exit("ERROR: The program is older than the code. In Visual "
                 "Studio choose Release | x64, then Build > Rebuild "
                 "Solution.")


def back_up_results():
    """Moves the old results to a new folder. Nothing is deleted."""
    if not os.path.exists("results"):
        os.mkdir("results")

    old_files = glob.glob(os.path.join("results", "*.csv"))
    for name in ["plots", "run_log.txt"]:
        filename = os.path.join("results", name)
        if os.path.exists(filename):
            old_files.append(filename)

    if len(old_files) > 0:
        backup = "results_backup_" + time.strftime("%Y%m%d_%H%M%S")
        os.mkdir(backup)
        for filename in old_files:
            shutil.move(filename, backup)
        print("Moved the old results to " + backup)


def run_program():
    """Runs the simulations. Prints the output and saves it in a file."""
    with open(os.path.join("results", "run_log.txt"), "w") as log:
        program = subprocess.Popen([PROGRAM], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in program.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = program.wait()

        message = "\nThe program finished without errors."
        if code != 0:
            message = "\nThe program stopped early, exit code " + str(code)
        message = message + " " + time.strftime("%m/%d/%Y %H:%M")
        print(message)
        log.write(message + "\n")


if sys.platform != "win32":
    sys.exit("ERROR: This script only works on Windows.")

already_running = is_running(PROGRAM_NAME)
if not already_running:
    check_program()

if not is_plugged_in():
    sys.exit("ERROR: The computer is using its battery. Plug it in first.")

# Only you can pause Windows Update, so open the page for it.
os.startfile("ms-settings:windowsupdate")
print("In the window that opened, click \"Pause for 1 week\".")
print("On a laptop, also leave the lid open.")
input("Then press Enter here to start.")

onedrive = find_onedrive()
close_onedrive = onedrive != "" and is_running("OneDrive.exe")

try:
    if not set_awake(True):
        sys.exit("ERROR: Windows did not allow the computer to stay awake.")
    turn_off_quick_edit()
    print("The computer will stay awake until the simulations finish.")

    if close_onedrive:
        subprocess.run([onedrive, "/shutdown"])
        time.sleep(5)
        print("Closed OneDrive. It opens again at the end.")

    if already_running:
        print("The simulations are already running. Keep this window open.")
        while is_running(PROGRAM_NAME):
            time.sleep(30)
        print("The simulations finished. " + time.strftime("%m/%d/%Y %H:%M"))
    else:
        back_up_results()
        run_program()
finally:
    # This part also runs if there was an error or Ctrl+C was pressed.
    set_awake(False)
    if close_onedrive:
        subprocess.Popen([onedrive, "/background"])
    print("The computer can sleep again.")
