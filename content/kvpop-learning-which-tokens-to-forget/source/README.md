# Sources for this post

The script behind the post's figures. The site builds only `../index.md` and the images it shows; nothing here is published as a page.

- `make_figures.py`: draws the eight figures into `../images` as SVG files, each in three versions for the AI slop slider: the clean figure, `-slop-medium` and `-slop-max`. Six figures are animations made only of CSS keyframes, with no scripts; visitors who ask for reduced motion see one fixed frame of each. The two charts are static. The slop versions run the same animations with another palette, font and decoration, on a transparent background. The accuracy and throughput numbers are written out in the script and come from the paper, [KVpop](https://arxiv.org/abs/2607.05061) (Table 1 and the batch-8 benchmark in the appendix).

Every figure embeds a subset of one of the site's fonts (Geist for the clean figures, Inter for the slop versions), so it looks the same whether it is opened on its own or shown in the post.

## Rebuild

With Python 3.10 or newer, `fonttools` and `brotli` (`pip install fonttools brotli`), and the site's dependencies installed (`npm ci` in the repository root, which provides the fonts), from this folder:

```sh
python -I make_figures.py
```

To look at an animation, open its SVG in a browser.
