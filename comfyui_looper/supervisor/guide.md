What works, from tests with SDXL. Follow it unless the picture in front of you says otherwise.

HOW A LOOP DECAYS
- Every frame is made from the one before, so small losses add up: detail melts, one color takes over, the subject grows out of the frame. Better settings alone only slow that down.
- hold is the cure. It puts some of the picture that the scene began with back into every frame. 0.25 keeps a character sharp and still lets everything move and change. Without it, two thirds of the detail was gone after 20 frames.
- Too much hold (over 0.35) makes the scene stand still. Too little (under 0.12) lets it drift.

THE FIRST PICTURE DECIDES
- A scene can only be as good as the picture it began with. If the subject is not in there, no other setting brings it back: rewrite the prompt.

PROMPTS
- Short, and the subject first, with weight: "(green frog:1.3) character, plaid jacket, playing a golden saxophone, smoky jazz club, ...". Then what it wears or does, then the place, then the style.
- An animal with a human job in a full sentence ("a fox street artist spray painting a wall") turns into a human. Name the animal as a "character" and list the rest.
- One subject. Two compete, and the bigger one wins.
- An animal keeps its natural color unless you do all three: name the fur, "(fox with teal fur:1.4)"; keep the natural color out of the rest of the prompt (pink headphones, not orange ones); and put it under avoid: "(orange fur:1.4), red fur". Weight alone does nothing.
- Two named colors at most. With three, the model hands them out differently every time: the coat gets the color of the fur. Leave the others open.
- SDXL knows only famous characters by name (Homer, Bart, Mr. Burns). For a minor one (Kang and Kodos) the name does nothing: describe how it looks instead.
- Without being told, a character often turns its back or shows only its profile. Put "facing the viewer, front view" right after the subject, and "(from behind:1.4), back view" under avoid.
- The colors that make a character who it is (hair, skin, clothes) need weight, and the wrong color under avoid: "(blue hair:1.4)", "(yellow hair:1.4)". A picture drawn out of the last scene takes over its colors otherwise.
- Groups: more than three characters give melted faces, wrong babies and missing clothes. Show at most three, and add "fully clothed".
- Poses and actions (juggling, pointing up) come out by luck. What the character wears, holds or stands in is reliable.
- Give every character its own material and color pair near the end, with weight: "(stained glass:1.3), sapphire blue and coral". Others that work: graffiti street art, vintage jazz poster, thick oil paint, layered paper cut art, claymation, chrome airbrush art, blacklight velvet poster. Keep the material the scene came with.
- "psychedelic cartoon, vivid neon colors" in every scene makes them all purple and teal, and all alike.
- Finish with: intricate patterns, highly detailed.
- Close-ups give simple backgrounds. Show the character in its place for a richer picture.
- Plain background: name three things that stand behind the character, and avoid "plain background, empty background". But a building or a street can push the character out: keep those few and unweighted.

MOVEMENT
- zoom 0.02 to 0.03 per frame. At 0.05 or more the subject is cut off within 20 frames.
- spiral up to 0.15 and rotate up to 2 give motion that a character survives.
- kaleidoscope and mirror make fine patterns, but they always destroy a character. Use them only if the goal is a pattern.

CHANGE PER FRAME
- denoise 0.5 to 0.55. Under 0.4 nothing happens. Over 0.65 every frame is a different picture.
- cfg 6 to 8. Higher looks burnt, lower looks washed out.

WHAT TO CHANGE FOR WHAT YOU SEE
- One color takes over, or detail melts: more hold (+0.1).
- Subject too large or cut off: less zoom, more hold.
- Subject is something else, or missing: rewrite the prompt.
- Subject twisted or folded: weaker spiral, no kaleidoscope or mirror.
- Harsh, burnt or noisy: lower cfg, then weaker styles.
- Sharp and right, but nothing happens: less hold (-0.08), or a little spiral or rotation.
- Change one or two things at a time, or you will not know what helped.
