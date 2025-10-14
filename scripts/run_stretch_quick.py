import os
import numpy as np
import opensim as osim

os.makedirs("data/out", exist_ok=True)

m = osim.Model("models/Arm26.osim")
state = m.initSystem()
coords = m.getCoordinateSet()
coords.get("r_shoulder_elev").setLocked(state, True)

act = osim.CoordinateActuator("r_elbow_flex")
act.setName("drive_elbow")
act.setOptimalForce(1e3)
act.setMinControl(-1e3); act.setMaxControl(1e3)
m.addForce(act)

t = np.asarray([0.00, 0.25, 0.50, 0.75, 1.50, 1.75, 2.00, 3.00], dtype=np.float64)
u = np.asarray([0.00, 50.0, 50.0,  0.0,  0.0,  50.0, 0.0, 0.0], dtype=np.float64)

# degree=3, N=len(t), times*, values*, name, smoothness
func = osim.GCVSpline(3, t.size, t, u, "elbow_drive", 0.0)

pc = osim.PrescribedController()
pc.addActuator(act)
pc.prescribeControlForActuator("drive_elbow", func)
m.addController(pc)

state = m.initSystem()
manager = osim.Manager(m)
manager.setIntegratorAccuracy(1e-2)
manager.initialize(state)
state = manager.integrate(1.0)

table = manager.getStateStorage().exportToTable()
osim.STOFileAdapter.write(table, "data/out/stretch_states_quick.sto")
print("OK: quick stretch (GCVSpline) -> data/out/stretch_states_quick.sto")
