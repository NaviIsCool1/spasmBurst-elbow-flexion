import opensim as osim

m = osim.Model("models/Arm26.osim")

# Lock shoulder; drive only the elbow
state = m.initSystem()
coords = m.getCoordinateSet()
coords.get("r_shoulder_elev").setLocked(state, True)

# Coordinate actuator (we'll prescribe its control over time)
act = osim.CoordinateActuator("r_elbow_flex")
act.setName("drive_elbow")
act.setOptimalForce(1e3)
act.setMinControl(-1e3); act.setMaxControl(1e3)
m.addForce(act)

# Time/value knots (torque-like control to move the elbow fast)
t = [0.00, 0.25, 0.50, 0.75, 1.50, 1.75, 2.00, 3.00]
u = [0.00, 50.0, 50.0,  0.0,  0.0,  50.0, 0.0, 0.0]

# GCVSpline signature in Python: (degree, N, times, values, name[, smoothness])
func = osim.GCVSpline(3, len(t), t, u, "elbow_drive")

pc = osim.PrescribedController()
pc.addActuator(act)
pc.prescribeControlForActuator("drive_elbow", func)
m.addController(pc)

# Simulate ~3 s and save states
state = m.initSystem()
manager = osim.Manager(m); manager.initialize(state)
state = manager.integrate(3.0)

table = manager.getStateStorage().exportToTable()
osim.STOFileAdapter.write(table, "data/out/stretch_states.sto")
print("OK: stretch simulated -> data/out/stretch_states.sto")
