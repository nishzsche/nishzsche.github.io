---
layout: post
title: "My tape measure and three AI models disagree about my ceiling"
date: 2027-01-01 23:58:55 +0530
tags: [exploration, deep-learning]
question: "Can AI measure a room from photos?"
description: "I measured my living room ceiling at 260 cm. Three AI models, working from photos, all say 280 or more. My guess is written down before I measure again."
icon: /public/drawings/20261028-175141.jpg
icon_caption: "Inktober #18, Flightless: a kiwi in flying goggles. Having the right equipment isn't the same as getting off the ground."
---

*I measured my living room ceiling at 260 cm. Three AI models, working from photos of the room, all say 280 or more. I think they're right, and I'm writing that down before I measure again.*

## What I'm Curious About

I'm learning 3D vision, and I wanted to learn it on something I could check: the flat I live in. So can AI measure a room from phone photos? And when it disagrees with my tape measure, which one should I believe?

## What I've Found So Far

I took 16 photos of my living room. [MapAnything](https://github.com/facebookresearch/map-anything), an open model from Meta, turned them into a 3D scan. I also showed 15 of them to two AI chatbots. All three estimates were given the room's width, 330 cm, and none of my other measurements.

Here is the scan from above. The left one came from a video full of close-ups, which gave it double walls. The right one came from the photos.

{% include chart.html src="/public/images/measuring-a-room/scans.png" alt="The same room seen from above in three scans: double walls when the video included close-ups, clean single walls from wide shots and from photos." words="Three top-down views of one room, drawn at the same width. The first scan, from a whole video with close-ups, shows several walls two or three times. The second, from the wide half of the same video, and the third, from 16 photos, show most walls once." eager=true %}

| cm | My tape | 3D scan | GPT-6.3 Astra | Claude Opus 5.6 |
|---|---|---|---|---|
| Ceiling | 260 | 285 | 282 | 280 |
| Length | 540 | 564 | 575 | 565 |
| Door height | 210 | 216 | 212 | 207 |

On the door, everyone is within 6 cm of my tape. On the ceiling and the length, the three agree with each other and not with me.

That isn't quite three against one. They all saw the same photos and all lean on my width. And a scan can be badly wrong: my first try, from a video, put the ceiling at 211 cm, because the code mistook clutter for the floor.

My tape isn't innocent either. My first ceiling reading was 250 cm, and my second was 260.

**My guess: the AI is right, and the ceiling is nearer 280 cm.**

## What I'm Still Wondering

- **How big is the gap above the door?** My numbers leave 50 cm between the door and the ceiling. The scan and both chatbots say 70 to 73. One measurement should settle it.
- **If my ceiling is wrong, is my length wrong too?** Or is that one the AI's mistake?
- **How much rests on the width I gave them?** Before any correction, three scans of this room came out 350, 307 and 355 cm wide.

---

*I built the scanning code with Claude Code. The Claude in the table was a separate run that saw only the photos and the width.*
