"""The gripper's dimensions, in mm. Change these (and only these) when the gripper changes.

Used by grip.py (where on an object to grip) and belt_pick.py (keeping the open gripper off the
side walls). Plain Python, no imports, so the robot scripts (system python3) can load it.

Current gripper: pneumatic gripper, fingers measured by the operator on 2026-11-27: 75 mm between the
open fingertips, each 2 mm thick and 16 mm wide.
"""

OPEN_GAP_MM = 75.0      # between the inner faces of the fully open fingertips
FINGER_THICK_MM = 2.0   # one fingertip's thickness in the closing direction
TOOL_WIDTH_MM = 16.0    # the fingers' width the other way (along the gripped section)

# The gripper's outline, fully open, as half sizes from its centre (belt_pick.Walls uses these).
TOOL_ACROSS_MM = OPEN_GAP_MM / 2 + FINGER_THICK_MM   # 39.5: centre to the outside of an open fingertip
TOOL_ALONG_MM = TOOL_WIDTH_MM / 2                     # 8
