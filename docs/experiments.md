# Experiments

Small questions, answered with this library. Each configuration runs with several seeds, because one lucky run proves
nothing. The raw numbers are in `experiments/results`.

```sh
node experiments/induction.ts     # about 8 minutes on 4 cores
node experiments/flow-target.ts   # about 3 minutes
node experiments/grokking.ts    # about 8 minutes
node experiments/plot.ts          # draws the figures
```

## How does a transformer look something up?

**Question.** Given `… K 7 … K`, a language model should guess `7`. Work on interpretability
([Olsson et al., 2022](https://arxiv.org/abs/2209.11895)) found that transformers do this with a team of two attention
heads in different layers. One layer should then not be enough. Does that show up in models this small?

**Setup.** Rows of 32 random tokens out of 24. Each row starts to repeat itself after 6 to 20 places. The length
changes from row to row, so always looking the same number of places back is no help. Transformers of width 48 with four
heads, with one layer or two, five seeds each, 3,000 steps. The score is the average surprise in the repeated part,
where pure guessing gives ln 24 = 3.18.

![Loss and attention during training](images/induction.svg)

**Result.** All five two-layer models solve it (surprise 0.004 to 0.06). All five one-layer models stay near 1.86.
The two-layer models improve suddenly, around step 200, and at the same moment heads in the second layer start to look at
the token that came next last time.

**Is that the mechanism?** Removing one head at a time from the trained two-layer models tells more:

| Seed | Surprise, all heads | Worst head removed, layer 1 | Worst head removed, layer 2 |
| ---: | ---: | ---: | ---: |
| 1 | 0.006 | 7.28 | 0.027 |
| 2 | 0.020 | 4.47 | 0.056 |
| 3 | 0.064 | 3.80 | 0.090 |
| 4 | 0.008 | 11.62 | 0.058 |
| 5 | 0.004 | 9.88 | 0.034 |

In every model a single head in the first layer carries the skill, and without it the model does worse than guessing. In four of
five it is also the head that looks most at the token just before. That fits the theory: the first layer notes "I come after a K" on
each token, and the second layer looks for that note. The four heads of the second layer all do the same
job, so each of them alone can be spared.

**What it does not show.** One head was removed at a time, so shared work between first-layer heads is only partly visible.
In seed 2 the looking back is split between two heads. And the one-layer model is not useless: at 1.86 it has probably
learned that recent tokens are likely to return.

The **Lookup** lab in the playground is this experiment, live, with 26 letters. Type a word, begin it again, and remove
heads yourself.

## When does learning by heart turn into a method?

**Question.** Networks trained on part of an addition table can get every practised sum right, stay hopeless at the rest,
and much later start to get those right too. [Power et al. (2022)](https://arxiv.org/abs/2201.02177) called this
grokking. What brings it about, and what does the network find?

**Setup.** Sums on a clock with 59 hours: 45 + 30 is 16. A vector for each number, one hidden layer of 128, squared
([Gromov, 2023](https://arxiv.org/abs/2301.02679) used the same kind of network). It practises half of all sums, all of them
in every step. If it practises a + b, then b + a is practised too, so the other half is really new. 2,000 steps, five
strengths of the pull that shrinks weights towards zero (weight decay), five seeds each.

![Right answers on new sums during training, and with parts removed](images/grokking.svg)

**Result.** All 25 networks know their half after 60 to 80 steps, when they get at most 0.2% of the new sums right. What comes next
depends on the pull. Without it nothing comes: below 0.4% after 2,000 steps. With a pull of 3, 90% of the new sums are right after 440 to 730
steps, and at least 99% in the end. Knowing by heart takes large weights and a method gets by with small ones, so the pull
favours the method.

**What is the method?** Take the vectors apart into waves that go around 1 to 29 times while counting from 0 to 58. A
few waves come to stand out, each placing the numbers on a circle, where adding is turning.
[Nanda et al. (2023)](https://arxiv.org/abs/2301.05217) found the same in a transformer. To test that the circles do the work, the trained networks answered with only the six strongest, and with
everything but those:

| Pull | Everything | Only six circles | All but the circles |
| ---: | ---: | ---: | ---: |
| 0 | 0% | 4 to 8% | 0% |
| 0.5 | 29 to 73% | 35 to 85% | 1 to 3% |
| 1 | 82 to 97% | 69 to 92% | 2 to 3% |
| 2 | 99 to 100% | 93 to 98% | 4 to 10% |
| 3 | 99 to 100% | 95 to 100% | 2 to 5% |

**A surprise.** With a pull of 0.5, *removing* everything but the circles makes all five networks better at new sums. The method is
already there, drowned out by what was learned by heart.

**What it does not show.** One size of clock, one share of practised sums and one learning rate. The chance level is 1.7%, so
the last column is slightly above it in places: more than six circles carry something, or the vectors' average does.

The **Addition** lab is this experiment with a pull of 3 or of nothing.

## Predict the picture, or the direction?

**Question.** The handwriting model walks from noise to a digit. The network can output the finished digit or the direction
to walk in. Each can be computed from the other, so does it matter?

**Setup.** The same network, loss, data and learning rate. Only the meaning of the output changes. Four widths, three
seeds, 1,000 steps. A digit has 196 pixels. "Reads as asked" means that the most similar of 8,000 real digits has the right
label. For real unseen digits that is so for 94%.

![Loss and readability by width](images/flow-target.svg)

**Result.** It matters a lot when the network is narrower than the picture. At width 32, predicting the picture gives 87
to 91% readable digits, and predicting the direction 67%. At width 256 the gap nearly closes: 97% against 91 to 94%.

**Why.** The direction is "picture minus noise", so it contains the noise, and noise in 196 pixels needs 196 numbers. A
layer 32 wide can pass on only 32. Digits have so much structure that far fewer numbers describe them.
[Li and He (2025)](https://arxiv.org/abs/2511.13720) make the same point for large image models.

**What it does not show.** Both used the same learning rate, chosen while predicting pictures. A tuned rate could help
the other side somewhat. It could not get around the width.
