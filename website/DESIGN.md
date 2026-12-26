# Pefforza website: design

## Direction

The page is the game. A visitor should be able to drop a disc within seconds of arriving, without scrolling on a laptop or phone. Everything else explains the Python project and stays short.

Order, enforced by `scripts/verify-build.mjs`:

1. **Intro:** one literal heading and one sentence.
2. **Playable board:** turn status, difficulty, and New game sit directly beside or above it.
3. **How it works:** three static figures for board detection, move selection, and physical guidance.
4. **Run the Python version:** install commands, then one command per way to play.
5. **Footer:** author credit and license.

## Visual language

- Near-black background, cobalt board, warm red and acid yellow discs. The board is the one dominant element.
- Red always means the human and yellow always means the AI. Discs also carry × and ○ so color is never the only cue. Outside the board, yellow appears only in the wordmark, focus outlines, link hover, and Try again.
- Space Grotesk for all text. Space Mono only for commands and paths.
- Hierarchy comes from size and spacing. No nested borders, glows, or gradients.

## Copy

- Plain and literal. No slogans, eyebrow labels, section numbers, or all caps.
- State a fact once. Do not print a version number: the page is deployed from `main`, so it would go stale. Commands must match the entry points in `pyproject.toml`.
- Describe limits honestly. Board detection has only been tested on rendered scenes, and the page says so until that changes.

## Figures

All three figures show one real position (`lib/example.ts`) with the AI to move. The result under each column is exact, and `tests/game.test.ts` solves the position again to prove it. The figures are drawn on the server and need no JavaScript.

## Motion

Motion only reports game events: a disc drops, and the winning four pulse twice. The page scrolls natively. With `prefers-reduced-motion`, both animations are off and nothing else changes.

## Fallbacks

- Without JavaScript, a message explains that the game needs it, inactive controls are hidden, and every launch command is visible.
- If the worker fails or takes more than 12 seconds, the status offers Try again and keeps the position.

## Image asset

- Tool: built-in `image_gen`; one request, no variants.
- Use: supporting artwork beside the install steps and the social preview image. It is never placed next to the playable board, where it could be mistaken for the game.
- Output: `public/images/pefforza-hero.webp`, 1536 × 1024; compressed from the generated PNG for a roughly 100 KB payload.
- Inspected: full seven-column, six-row board, stacked discs, dark text-safe negative space, blue/red/yellow palette, no text or watermarks.
- Prompt:

> Use case: product-mockup — right-hand website hero. Nearly black pure charcoal (#090a09) studio background blending into a dark webpage. A Connect Four game: deep cobalt-blue machined acrylic board with a true grid of seven columns and six rows of circular holes, entire board visible, floating at subtle 3/4 perspective rotated 12 degrees; red-orange and luminous chartreuse-yellow discs with thick beveled edges arranged as a plausible partially played game stacked from the bottom up; a few red/yellow discs gently suspended above and around. Landscape 1536x1024; huge negative space on the left 45% for text, subject fills the right 55%. High-end CGI product still life; sleek editorial industrial toy design meets experimental Swiss art direction; tactile satin materials; dramatic focused softbox lighting, fine rim light, crisp physical shadows. Vibrant acid chartreuse/cobalt/red-orange contrast. No text, logos, watermarks, or interface; no pink/purple neon; no sci-fi clutter.
