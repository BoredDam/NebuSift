# NebuSift - tools for Star Nebula decomposition in Astrophotography image processing


**Star removal** in the context of **nebulae astrophotography** (also known as **Star Nebula Decomposition**) is a task that consists in the separation of an astrophotograph of a picture in two different layers:
- **a star-mask**, containing only the stars of the original picture;
- **a starless image**, containing everything that was not recognized as a star.

The layers we obtain from this process can then be used for a cleaner approach to post-processing.

State of art approaches are based on neural networks-based software, such as StarNet2.
With this project we try alternative non-AI approaches to this task.

## Minimum filter based approach

```
python3 src/minimum.py Witch-head-nebula.tif 7
```


![](./media/og.png)
![](./media/stars.png)
![](./media/starless.png)


> *Project for my Multimedia and laboratory course (LM-18, University of Catania).*
