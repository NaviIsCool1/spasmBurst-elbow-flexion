import opensim as osim

m = osim.Model("models/Arm26.osim")
state = m.initSystem()

# Lock shoulder, move only the elbow
coords = m.getCoordinateSet()
coords.get("r_shoulder_elev").setLocked(state, True)

# Set elbow flexion to 1.0 rad (~57°) and print it back
coords.get("r_elbow_flex").setValue(state, 1.0)
m.realizePosition(state)
val = coords.get("r_elbow_flex").getValue(state)
print("Elbow flex (rad):", round(val, 3))
print("OK: elbow coordinate is controllable")
