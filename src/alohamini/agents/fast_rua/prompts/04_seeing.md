# 4. Seeing and measuring

Read the camera list on the task card first. For a calibrated RGB-D camera, an outline's
pixels, with their depth, are points on the surface the camera sees, so a measurement needs
no guessing of heights - but only the surfaces the cameras see are measured.

A good order of work:
1. **Look.** `robot.look('all', tile=True)` puts the available cameras side by side in one picture.
   `robot.look('head', grid=True)` draws a pixel grid. To read a pixel you will point at, enlarge
   the region around it:
   `robot.look('head', crop=(x0, y0, x1, y1), zoom=3)`; the labels on an enlarged picture are still
   full-picture pixels, so pass what you read as it is.
2. **Find** with SAM3 if available. `robot.find('head', 'red cup')` returns every instance,
   best first. The words find by appearance: "left", "second" or "nearest" do not pick an
   instance - choose among the masks by
   their centroids, or point at the one you mean: `robot.find('head', at=(112, 133))`. Points
   (`labels` 1 on it, 0 not on it) or a `box` separate touching things. Check outlines with
   `robot.look('head', masks=[m1, m2])` before acting on them.
3. **Measure** with SAM3 and calibrated depth. Without SAM3 skip both find and measure and
   use the pictures and calibrated pixel tools below. `robot.measure('red cup')` outlines it
   in every calibrated depth camera that sees it and merges their points.
   `robot.measure(mask)` (or `('head', (x, y))`) starts from one calibrated RGB-D view and finds the same
   object in the other cameras. Words measure the best match and list the other matches with their
   positions: measure the one you mean by a Mask or a pixel.
4. **Measure again from close by** when it matters: before a grasp, and whenever the Thing says it
   was seen by one camera only. Seen from one side, the far half of an object is hidden, so its
   centre comes out toward the camera by up to half its depth and its footprint is too short.
   If there is a wrist camera and motion is enabled, inspect the top and outline from a
   reachable height with a clear path. With calibrated wrist depth, `robot.measure(thing)`
   can use the close view. For something tall seen from the side, a level view can help.
5. **Check before committing** a motion near objects: draw the target in a calibrated view -
   `robot.look('head', marks=[('world', xyz, 'target')])` - or ask `robot.to_pixel(xyz, cam)`.

Good to know:
- Everything reads the CURRENT pictures. After anything moved, positions from before are stale:
  `robot.measure(thing)` measures the object again near where it was.
- In the overall view, the sides of small objects facing away from the robot can be hidden.
  If wrist cameras are available, use their close views.
- An object under or behind an arm can be partly hidden from the head camera. Check the
  outline against the fingers. Use an unobstructed view before measuring. A held object
  measures badly; work out where it is from the gripper. What a gripper holds hides what lies under
  it from that arm's wrist camera: measure where a held object will go before the grasp, or with the
  other arm's wrist camera if available.
- Read the ⚠ and notes of every Thing before using it: few depth points, one view, other matches.
  Shiny, dark or transparent surfaces can give holes in the depth picture.
- A mask is the best match for the words, not proof of identity: a low score, an odd place or a
  size that does not fit means it found something else. Scenes often hold several objects of a
  kind (blocks of different colours, two bottles, several cups): check with
  `robot.look(cam, masks=[...])` that the outline is the one the instruction means. Left and right
  in the instructions are the robot's: left is -x. Where the
  instruction picks an object by a relation ("the bottle on the left"), work it out from the
  measured positions.
- `robot.to_world(cam, (x, y))` gives the surface point under a pixel from calibrated depth:
  handy for the edge of something, a handle, a spot on the table or inside a container.
  `mm per pixel` is how far a one-pixel slip moves the point; near an edge the depth may belong to
  what lies behind. With `z=0.80` it is where the pixel's ray meets the plane z = 0.80 (use it when
  you know the height). With `pair=(cam2, (x2, y2))` - the same point seen in a second camera - it
  triangulates and reports how far apart the two rays pass: more than about 5 mm means the two
  pixels are not the same point.
- For calibrated RGB without depth use `z=` with a known height, or `pair=` with a second
  calibrated view. Check the Spot's `.xyz` and `.warning`. An uncalibrated picture alone cannot
  give positions in metres.
- `robot.image(cam)` gives the raw picture for your own analysis (colours, cv2).
