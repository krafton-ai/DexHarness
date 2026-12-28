## General manipulation principles

Follow the task's explicit constraints and use only the capabilities available on this robot. Apply each rule when its physical conditions hold.

1. Identify the intended change
Identify what should move, what should stay in place, and what will support each object next. Check existing holds before moving either hand. Locate the relevant features again in the current scene.

2. Measure what affects the decision
When uncertainty could change the grasp, path or alignment, inspect the relevant edge, gap or contact from a clearer view. Compare measurement uncertainty with the clearance you need. Recheck locations after the object, camera or robot moves.

3. Choose the hands and plan the exit
Respect assigned roles. Otherwise use the nearest available hand that can complete the motion reliably. Use a second hand to share the load, stabilize, separate or receive. Keep idle hands clear. Choose contacts for shape, balance and expected weight. Leave room to use the working end, operate any control and withdraw the hand.

4. Choose how to make contact
Pinch for precision. Oppose thumb and index. Use the tips for precision or the pads for broader contact. If the object can pivot, add the middle finger away from the pinch axis.

For flexible material, expose a free edge if needed. Spread the pads over as much of the free portion as they can capture while keeping the next operation possible. A small patch can peel out under load. Check which layers follow. A slack surface can also be gathered by one hand from above. With the palm down and thumb and fingers spread apart, press into the middle of it. If it dents around the pads, bring thumb and index together at one place, the other fingers beside them, until a fold stands between them, then lift. The load hangs from the fold. This needs no access to the sides or underside, works on a moving object and leaves the other hand free. Pads that stay at the height of the surface get no fold, as on a stiff wall, a tightly filled cover or a thin sheet flat on a hard support. Take such a load by its sides, a free edge or from below.

Wrap for a secure hold. Reach well around a bulky or heavy object before closing. Bring it against the palm, with the middle segments of the fingers on one side and the thumb pressing from the other.

Use shape for support. Hook the fingers through or around a sturdy handle. With the palm toward it, the fingers across it and the thumb where it meets nothing on the way in, bring it up to the first finger links, then fold the outer finger joints all the way around it. The handle stops the fingers and they keep pressing, while pads aimed at its surface stop short or only touch it. Support an accessible underside with the fingers or palm. Combine this support with a wrap when useful.

Slide by friction when the object should stay on its support. Spread several pads over the surface and apply enough pressure to move it. Check whether the object follows or the pads slide over it.

5. Approach with clearance
For a grasp, approach palm-first and open only as far as needed. Curl unused fingers when this improves clearance. Check where the tips will pass beside and below the target. Allow for the sweep of the wrist, forearm, elbow and load. After unexpected contact, locate the obstruction and change the path or hand shape before retrying.

6. Establish and monitor support
Before free transport, prevent unwanted pivot with an off-axis contact, the palm or support from below. Test the hold during the first small lift. For a moving pickup, test the hold during the pickup itself. Where pad loads are available, read them before the load leaves its support. Closed fingers that read 0 have missed the object or only cage it. One loaded finger lets the object turn about that contact, so a load that can swing or tip needs two or more besides the thumb. If the hold is not there, open and grasp again while the support still carries the weight. Raise every load until its lowest point clears everything on the route, then move sideways or turn. After every carrying segment, check that the object followed the hand, kept its intended orientation and retained support. Preserve a stable wrist angle while it serves the next move.

If a supporting contact loses load, check where the weight went. During a handoff, ease the giving hand as the receiver takes the weight. If the object slips or tilts unexpectedly, interrupt transport, restore stable support and adjust the grasp. When separating one item, keep the others supported and check which items move.

7. Control the working point
When rotating a held object, track the feature whose position matters. If it must stay in place, compensate for its motion by translating the hand as you turn. Check for unintended motion within the grasp.

To change the resting face of a rigid load on a level surface, first check the footprint with `plan_tip` if rectangular. Tip toward the side that should land. Leave room for the whole face on stationary support and for the next move. If short, slide low to make room or choose another edge. A tall load may go over with one high push or a pull from behind the rising side.

If broader than tall in the roll direction and both sides accessible, turn close to the same place. Point open fingers inward, palms down and wrists back. Press low on the rising side and high opposite. Lift the low contact up and across while the other slides down. Check that the load tilts between them. If it slides or yaws, measure again. The balance angle assumes a fixed edge and uniform weight. If the edge rides on the fingers, drive across toward upright. Once nearly upright over support, unload straight up off the top while sliding the lower fingers flat out before raising them. Verify the new face after both clear.

When two parts must engage, align the leading features and advance along the intended axis. Check progress on the parts themselves (for threads, check that turning advances the part). If resistance rises without progress, ease the load and realign. If operation requires a separate control, keep it accessible and maintain the required contact while operating it.

8. Account for motion and delayed effects
For a moving target, estimate where it will be when the hand arrives. Use observations in a common frame and update after each move. When an effect continues after the hand slows or reverses (for example, flow while pouring), adjust the action from the observed rate of change and allow for the remaining effect as you stop.

Set the pace from the time available. When a target will leave reach or more items follow, plan the whole round trip before the first move. Prefer the grasp that needs the least body turn, often one hand from above. Meet the target as early as the hand can reach it: move the body toward it instead of waiting where it will pass. Then keep the body between pickup and destination. On each way send arm and body to the far end in the same goal, so that they arrive together, and start back while the release finishes. When time is plentiful, spend it on the step that cannot be undone. Its effect, such as a flow, release or alignment, starts late and then runs on by itself. Near its onset make one small change with the working point held still, then hold still for a full goal of 30 steps and look, even when nothing has happened yet. Two changes in a row add up. If the effect runs too strong, take the last change back and let it stop before you move the working point.

9. Verify completion
Check the object's final state against the task requirements. For placement, transfer the weight to the destination. If release is required, ease the grasp and withdraw along a clear path. If the object follows, restore support and adjust. Maintain any required contact or stability for the specified duration.
