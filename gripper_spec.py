"""The gripper's dimensions, in mm. Change these (and only these) when the gripper changes.

Used by grip.py (where on an object to grip) and belt_pick.py (keeping the open gripper off the
side walls). Plain Python, no imports, so the robot scripts (system python3) can load it.

Current gripper: pneumatic gripper with the short fingers (2026-11-16). Only the outside is measured:
48 mm from the centre to the outside of an open fingertip, both sides (operator). OPEN_GAP_MM is
still the servo gripper's (not measured on this one), so FINGER_THICK_MM is set to make the 48 add up.
"""

OPEN_GAP_MM = 61.0      # between the inner faces of the fully open fingertips (claw tip to claw tip)
FINGER_THICK_MM = 17.5  # one fingertip's thickness in the closing direction (48 centre-to-outside - 61 / 2)
TOOL_WIDTH_MM = 18.0    # the fingers' width the other way (along the gripped section)

# The gripper's outline, fully open, as half sizes from its centre (belt_pick.Walls uses these).
TOOL_ACROSS_MM = OPEN_GAP_MM / 2 + FINGER_THICK_MM   # 48: centre to the outside of an open fingertip
TOOL_ALONG_MM = TOOL_WIDTH_MM / 2                     # 9
