# Harness and service plan | not a wiring diagram

These are routing reservations, not a routed electrical system. Confirm actual plug dimensions, current and bend limits with disconnected samples before committing space. The existing red and black Blender runs indicate intent only. A real service loop must follow each articulation without pulling a connector, entering a link path or loading the pan drive. Keep leads removable before servicing the front or rear stack. Never use an assumed stall torque to choose a current limit.

| Branch | Drive functions | Path to try on an inert jig | First obstruction to check |
|---|---|---|---|
| Left and right leg, six per side | yaw, roll, pitch, knee, ankle A/B | Exit rear bay on same side. Tie to fixed bridge first. Feed thigh via separate yaw and roll loops; carry the ankle pair behind the knee to the shin. | Opposite knee crank, inboard ankle ball studs, exposed pushrods and card edge |
| Left and right arm, three per side | swing, raise, flex | Fan outward at the top of 70. Keep the first connector static; loop under 51 to the upper frame for the elbow. | Behind shoulder horn and between top of tilt carrier and raised arms |
| Neck, two | pan, tilt | Take pan branch to the fixed base. Bring the tilt lead to the rear of 71 via a broad U loop across the yaw axis. | Trapped lead under T or crossing the pan key; leave a separate loop for any optic |
| Pack and controllers | storage, regulation, logic | Front disconnect must remain accessible. Route along one side of the fixed back rail; check full gauge withdrawal. | Front keeper, rear tray, processor ports, thermal clearance |

This plan requires twenty independent servo command channels and a common timing reference. The controller, two converter blocks and battery remain spatial allocations only. No electrical topology, real channel assignment, wire gauge, fuse, BEC, pack chemistry, charger, live connector or regulator is specified. The simulation assumes each joint independently has full torque available. It does not model shared rail sag, brownouts or thermal protection. Test one actuator with a restrained fixture and measure performance and demand before selecting a supply or controller. The simulated head is a rotation test, not a functioning vision system.
