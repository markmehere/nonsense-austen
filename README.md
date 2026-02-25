# Nonsense, Austen

_The **most** important nothing_

**Nonsense, Austen** is a simplified version of Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT).

Trained on Jane Austen's works, the game produces a short paragraph of Austen-like gibberish in the form of a letter.

It uses an [envelope animation design](https://codepen.io/MrBlank/pen/JjXxovL) by Josh Nichols as well as sounds by [akelley6](https://freesound.org/people/akelley6/sounds/825719/) and [21100375](https://freesound.org/people/21100375/sounds/593146/). The font chosen is [Ms Madi](https://fonts.google.com/specimen/Ms+Madi).

### Motivation

AI is experiencing a complicated moment. While many of the concepts are similar to what I learned in university, the transformer model and the parallel compute power of GPUs has radically changed the utility and results of AI.

Much of the conversation, both for and against AI, is not done from an informed point of view. If you have the compute power, another project I briefly worked on, [Jan](https://jan.ai/), is worth a look as it demonstrates just how powerful local LLMs can be.

Inference (a.k.a. AI text generation) is often simpler than people expect. This game illustrates that half-way effective inference is possible in-browser on even modest hardware. If people (like you) look at the code, they see a relatively straightforward architecture that works by guessing the next word, adding it to the input and repeating the process. Indeed, I often consider GPTs to be predictive text on steroids.

With this understanding it's possible to form a view on the game itself. Is it neat? Educational? Just AI slop? Austen-like but twenty times worse? A reflection of the problem with AI: stealing other's work, venturing into artistic fields and then capturing attention with mediocre performances? All these viewpoints are valid.

### Requirements

* Training expects a NVIDIA CUDA GPU. On an NVIDIA RTX 5060 Ti 16G training takes around twelve minutes.
* It should be possible to move training to the M1 architecture for the motivated developer.
* Software requirements for training are listed in `requirements.txt` and include Python >=3.10, PyTorch 2.10 and ONNX 1.20.
* Inference (done by the folks who use the game) is possible on almost any full-powered laptop or desktop from the last five years running Chrome or Edge.
* My MacBook Pro 2019 2.4GHz i5 8GB runs it just fine with an iGPU; despite these modest specs inference completes in less than 30 seconds.
* Inference is generally not possible on mobiles - not because they lack the power; but because for user experience reasons mobiles disable WebGPU usage.
* Where WebGPU is not available, the game runs on pre-prepared answers and the user is alerted to this on the credits page.
* Inference without any GPU acceleration is very slow and presently disabled.

### Run

```sh
# setup your Python >=3.10 venv environment per requirements.txt
python prepare.py               # to create train.bin and val.bin
python train.py                 # to create chkpt.pt
python makeonnx.py              # to create austen-split.* and austen.onnx
python sample.py 100            # to create fakes.json
python run.py                   # to serve project locally at 0.0.0.0:8000 (will be available remotely)
```

This should produce a short piece of prose such as:

> He gave up a friend of a bitterer sting, and whose exploration should have done.
>
> “I do not know, my love,” replied Mrs. Palmer, “thank you, that you are not of course that Colonel and Mrs. Forster.”
>
> “I dare say she does not.”
>
> “He has started now, I confess,” said she. “This is very much likely to me.”
>
> What a highly collection of sentiment for many, it is possible for most interesting presumptions and looks? There is a few lines for minutes, indeed! It is what a pity him should.

### Distribute

```sh
# macOS / Linux
cd dist
zip -r ../austen.zip .
cd ..
```

```cmd
:: Windows (cmd)
cd dist
powershell Compress-Archive -Path * -DestinationPath ..\austen.zip
cd ..
```

### Technical details

In nanoGPT, Karpathy took [the GPT architecture](https://en.wikipedia.org/wiki/Generative_pre-trained_transformer#/media/File:Full_GPT_architecture.svg) and distilled it into its near-simplest form. It seemed important to Karpathy that developers not just be able to tweak existing models but train their own from scratch.

Recognising that GPT-2's 50,000+ tokens were prohibitive for such a task. Karpathy decided to allow a GPT to be trained on a character-by-character basis shrinking the model's vocabulary space from 50k down to roughly 80 (the alphabet plus change).

Using PyTorch's standard models to do much of the heavy lifting. Karpathy's results are truly impressive. Although the sentences rarely make sense, the individual words usually do and the rhythm of prose mimics the original author. Even the words the AI make-up sound plausible.

This code is actually both simpler and shorter than Karpathy's but that means some of the flexibility has been removed. The code now only runs on a single GPU and the configuration allowing you to hunt for optimal parameters has been removed.

The trained model is 10.65M parameters.

### Authors

The authors are:

* Andrej Karpathy - creator of nanoGPT and the Shakespeare-by-character model
* Mark Pazolli - author of this README, the repository and the ONNX exporter script
* Jane Austen - sole provider of the training data for this model
* Josh Nichols - developer of the hearts and letter animation used by this game
* akelley6 - composer of the chime used by the game

### License

The code is released under the MIT License, see `LICENSE.txt`.
