# Hexapawn AI Statistics

This project is about an *AI* project I did in school recently. Whenever I refer to *AI* or the *AI* in this project it is always about the simulated *AI* that is playing the game, which is simply an algorithm that does stuff based on previous results.

If anyone is **interested in using this in any way**, you are more than welcome to.

**Note: You can click most code blocks as a link.**

## Background

I made this project to try and find good strategies for how to train the *AI* so it would learn **fast and efficiently** for a gangme we were studying. The project didn't start as ambitious as has later became, so I apologize in advance for the spaghetti code with global variables that are declared in somewhat random places.

Since this project has just been about me trying to get results, **some things might not work/crash the code!** The best I can say for this is that it has been revised to work with entirely new systems and methods several times, so if it does, the best thing you can try is:

* Check [:file_folder:`graphs`](graphs/) or [:file_folder:`data`](data/) for existing info.
  * Warning that this info might also be flawed, since the code has changed a lot.
* **Debug** the code and see why it crashes... More on that later.

**Note: This isn't a *perfect model***, it's very possible that there are bugs in the implementation. *The human* here is also, well, not a *human*, it's really just another more random opponent of the *AI*. This means that if you are smart at training or *not* training it can either get trained a lot faster or a lot slower than the random Human that has been measured.

## How to use

1. Go into [`hexapawn_sim.py`](hexapawn_sim.py).
2. At the bottom of the file, call [`compile_many_training_sessions()`](hexapawn_sim.py#L643) with:
  a. `n_sessions` (number of different *AIs* you train).
  b. `n_games` (number of games each *AI* is trained).
3. Set the starting <a href="hexapawn_sim.py#L35"> <code>weights</code></a> (larger number means slower and more gradual training).
4. Run [`hexapawn_sim.py`](hexapawn_sim.py) (the result is stored inside [:file_folder:`data`](data/))
5. Go into [`hexapawn_graphs.py`](hexapawn_graphs.py).
6. Change the [`FILEPATH`](hexapawn_graphs.py#L29) to the correct file. The **generated filepath** will be `[training_method]/[weights]w[n_sessions]s[n_games]g`.
For instance, if:
  a. [`training_method = RmfeL.`](hexapawn_sim.py#L58)
  b. [`weights = 3`](hexapawn_sim.py#L35)
  c. `n_sessions = 1000`
  d. `n_games = 500`
Then `FILEPATH = Path("RmfeL.") / "3w_1000s_500g"`,
and the file is stored as :floppy_disk:`data/RmfeL./"3w_1000s_500g.npz"`.
7. Run [`hexapawn_graphs.py`](hexapawn_graphs.py).
8. The graphs are stored inside [:file_folder:`graphs`](graphs/). More specifically, it is stored at :file_folder:`graphs/[training_method]/[weights]w[n_sessions]s[n_games]g/`.

More details about the settings at [**Training Method**](#training-method) and [**Other Setttings**](#other-settings)

## The Game

Now, the game is a 3×3 grid where **black**, the *AI* is placed at the bottom and **white**, *the human* is at the top.

``` txt
[[1 1 1]
 [0 0 0]
 [2 2 2]]
```

<sub>Human is 1, *AI* is 2, empty cell is 0</sub>

They can move like **ordinary chess pawns**, either on cell forward into an empty cell or diagonal if taking an opposing pawn.<sup>[`sim.py, find_all_possible_moves(), ln.186`](hexapawn_sim.py#L186)</sup>

They can however **win in more ways**, by:

* Reaching the other side, so top for the *AI* and bottom for *the human*
* Taking all of *the other player's* pawns
* Making it so *the other player* can't make a move (what is normally **stalemate** but here is another way of winning)

<sup>[`sim.py, get_physical_winner(), ln.244`](hexapawn_sim.py#L244)</sup>

### The AI

*The AI* is really quite simple™. For every possible state the game can be in, it has a matchbox with a certain amount of beads **corresponding to different actions**. Two beads might be for moving the leftmost pawn forward and three might be for taking. Depending on the [`training_method`](hexapawn_sim.py#L58) it will choose a bead in a different way, but most methods just pick one randomly, meaning it will more **often chose an action with more beads**.<sup>[`sim.py, AI.ai_move(), ln.325`](hexapawn_sim.py#L325)</sup>

Once the game is over, *the AI* will recieve if it won or lost and what moves it made. It can then tweak the weights in the matchboxes depending on the [`training_method`](hexapawn_sim.py#L58). Almost all the *AIs* remove some beads from the latest picked matchbox if it lost, but some also remove from other ones or add when it wins.<sup>[`sim.py, AI.if_ai_lost(), ln.338`](hexapawn_sim.py#L338) and [`sim.py, AI.if_ai_won(), ln.373`](hexapawn_sim.py#L373)</sup>

#### Training Method

The [`training_method`](hexapawn_sim.py#L58) changes how *the AI* trains, mainly by **how it handles wins and losses**, but it can also affect other things. The default simplest method is called `RmfeL.`, which stands for *Remove for each Loss*. To make this one train to lose, you would input `RmfeL.(Lose)` instead. Here are all the training methods:

<!--
| Input             | Result                                          |
|-------------------|-------------------------------------------------|
| RmfeL.            | Remove (1 bead) for each loss                   |
| RmfeLaRmfeW.      | Remove (4 beads) for each loss and              |
|                   | remove (1 bead, at least 1 left) for each win.  |
| RmfeLaAfeW.       | Remove (2 beads) for each loss and              |
|                   | add (1 bead) for each win.                      |
| BackpropMajority. | Always choose the move with the highest weight, |
|                   | change the weights backwards depending on       |
|                   | how if it won or lost.                          |
|**Additions (end)**|                                                 |
| (Lose)            | Wins and losses are swapped, so it's            |
|                   | training to lose against the opponent.          |
| (AgainstAI)       | Instead of training against a random human      |
|                   | it's training against a copy of itself          |
|                   | trying to do the same thing. This was never     |
|                   | fully implemented, but has debris scattered     |
|                   | across the code. IT MIGHT CRASH IF USED         |

Markdown doesn't have readable tables, had to turn into HTML :(  -->

<table>
  <thead>
    <tr>
      <th>Input</th>
      <th>Result</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>RmfeL.</code></td>
      <td>Remove (1 bead) for each loss</td>
    </tr>
    <tr>
      <td><code>RmfeLaRmfeW.</code></td>
      <td>
        Remove (4 beads) for each loss and
        remove (1 bead, at least 1 left) for each win.
      </td>
    </tr>
    <tr>
      <td><code>RmfeLaAfeW.</code></td>
      <td>
        Remove (2 beads) for each loss and
        add (1 bead) for each win.
      </td>
    </tr>
    <tr>
      <td><code>BackpropMajority.</code></td>
      <td>
        Always choose the move with the highest weight,
        change the weights backwards depending on
        if it won or lost.
      </td>
    </tr>
    <tr>
      <td colspan="2"><strong>Additions (end)</strong></td>
    </tr>
    <tr>
      <td><code>(Lose)</code></td>
      <td>
        Wins and losses are swapped, so it's
        training to lose against the opponent.
      </td>
    </tr>
    <tr>
      <td><code>(AgainstAI)</code></td>
      <td>
        Instead of training against a random *human*
        it's training against a copy of itself
        trying to do the same thing. This was never
        fully implemented, but has debris scattered
        across the code.<br>
        <b>IT MIGHT CRASH IF USED!<b>
      </td>
    </tr>
  </tbody>
</table>

#### Other settings

<table>
  <thead>
    <tr>
      <th>Setting</th>
      <th>Result</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="hexapawn_sim.py#L35">
        <code>weights</code>
      </a></td>
      <td>
        Changes the starting <b>number of beads</b> for each
        action in each matchbox. Setting to 3 means that
        each action will have 3 beads, which will later be
        altered by <i>the AI</i>. In general, more beads means
        that it takes more games to train <i>the AI</i>.
      </td>
    </tr>
    <tr>
      <td><a href="hexapawn_sim.py#L39">
          <code>chance_for_deadly_move</code>
      </a></td>
      <td>
        Rolled when <i>the human</i> picks a move. If it passes
        <i>the human</i> will try to pick a move that
        <b>wins immediately</b>.
        <sup><a href="hexapawn_sim.py#L420">
          <code>sim.py, Game.human_move(), ln.420</code>
        </a></sup>
      </td>
    </tr>
    <tr>
      <td><a href="hexapawn_sim.py#L40">
        <code>chance_for_scared_move</code>
      </a></td>
      <td>
        Rolled when <i>the human</i> picks a move. If it passes
        <i>the human</i> will try to pick a move that
        <b>doesn't lose immediately</b>
        <sup><a href="hexapawn_sim.py#L428">
          <code>sim.py, Game.human_move(), ln.428</code>
        </a></sup>
      </td>
    </tr>
  </tbody>
</table>

I'd recomend **not touching any other variables**, most are just remnants of old features that won't work/planned features that were never implemented.

### The Simulation

`hexapawn_sim.py` does all of the work for simulating games. It can be run in several steps, but the ones I used the most are:

* [`training_session()`](hexapawn_sim.py#L539), which runs a given number of games using the specified [`training_method`](hexapawn_sim.py#L58)
* [`compile_many_training_sessions()`](hexapawn_sim.py#L643) which runs a specified amount of [`training_session()`](hexapawn_sim.py#L539)'s in parallel. This also stores data, see more later

The game is mainly handled by the [`Game`](hexapawn_sim.py#399) class. [`training_session()`](hexapawn_sim.py#L539) creates an instance. This initializes the `matchboxes` and `boardstate_to_matchbox` dicts if they haven't been already.<sup>[`sim.py, Game.__init__(), ln.400`](hexapawn_sim.py#L400)</sup>

Then [`training_session()`](hexapawn_sim.py#L539) calls [`play_game()`](hexapawn_sim.py#L447) as many times as requested. Inside [`play_game()`](hexapawn_sim.py#L447), it loops between letting *white*, *the human*, and *black*, *the AI*, play. Once someone has won it calls either [`if_ai_lost()`](hexapawn_sim.py#L338) or [`if_ai_won()`](hexapawn_sim.py#L373) and returns some statistics from the game, used by [`training_session()`](hexapawn_sim.py#L539) and later [`compile_many_training_sessions()`](hexapawn_sim.py#L643).

After every game, [`training_session()`](hexapawn_sim.py#L539) checks if *the AI* is unbeatable.<sup>[`sim.py, is_ai_unbeatable(), ln.532`](hexapawn_sim.py#L532)</sup> Once [`training_session()`](hexapawn_sim.py#L539) has looped through all the games,collect_data_from_training_session it returns the results and the [`Game`](hexapawn_sim.py#399) object.

### Collecting Data

[`collect_data_from_training_session()`](hexapawn_sim.py#560) does most of the work for compiling data. It does a [`training_session()`](hexapawn_sim.py#L539) in it. Using the [`Game`](hexapawn_sim.py#399) object and the other data returned by [`training_session()`](hexapawn_sim.py#L539) it creates and returns some *NumPy* arrays and dictionaries.

To make more readable data you use [`compile_many_training_sessions()`](hexapawn_sim.py#L643). To call it with your settings, **modify the existing call at the bottom of the file**. It takes the following inputs:

* `n_sessions`: **How many *AIs* to train**. More *AIs* are slower but gives better average data.
* `n_games`: **How many games each AI plays**. Needs to be enough to train most *AIs*, recomend to run a call with 5 sessions and 5000 games to see where they land then adjust to more sessions and fewer games.
* `filename=`: **What to store the result as**. Needs to be **a `Path` object ending with `.npz`!** (I'd recomend not setting this, it's a bit of a legacy feature.) By default it uses [`get_default_file_name()`](hexapawn_sim.py#L101)
* `n_workers=`: **How many CPU threads to use**. Recomend leaving this alone, it will use almost all of your CPU but still allow you to do other things.

### Graphs

The data is stored as an `.npz` file inside [:file_folder:`data`](data/). This data is graphed using [`hexapawn_graphs.py`](hexapawn_graphs.py) The only thing that needs to be changed is the `FILEPATH` variable, see how in [**How to use**](#how-to-use).

It generates 3 graphs, all in both `.png` and `.svg` formats using `matplotlib`.

#### `unbeatable.svg`

It shows the plot of number of games until *the AI* became unbeatable. In the top right, it also shows **the percentage not included because *the AI* didn't become unbeatable in the specified n_games**. The conclusion from this is either that you had a **too small `n_games`** or that the [`training_method`](hexapawn_sim.py#L58) isn't that good.
<sup>[`graphs.py, graph_game_that_ai_is_unbeatable(), ln.56`](hexapawn_graphs.py#L56)</sup>

#### `last_ten_total.svg`

It shows **how fast it trained**. This shows on average **how many times the *AIs* lost in the last 10 games**. Note that it is a *logarithmic scale*, so most of the improvement is in the top 20% of the screen. See the left bar for more accurate info.

Interestingly, *the curve* is different for the different training methods. It's already distored by the *logarithmic scale*, but I don't know why this happens.
<sup>[`graphs.py, graph_last_ten_totals(), ln.103`](hexapawn_graphs.py#L103)</sup>

#### `count_box.svg`

It shows the count of **encountering, winning and losing to a box** in the game, also on a *logarithmic scale*. It'll be around the same no matter the settings, but it's a nice reference for where *the AI* needs to train.

The `id`'s at the bottom are my own, and not related to the school project. Easiest way to see what it is, is to go to [`matchbox_to_id.txt`](matchbox_to_id.txt) where the boards are layed out. It regenerates this info on every run, but since it's deterministic, it'll always have the same `id`s.

**Note:** The `id`s also cover mirrored duplicates. So the following are the same to the program:

``` txt
[[0 1 1]    [[1 1 0]
 [1 0 0]     [0 0 1]
 [2 2 2]]    [2 2 2]]
```

<sup>[`sim.py, get_matchbox_id(), ln.131`](hexapawn_sim.py#L131)</sup>

## The Future

First, **thanks for reading this!** A lot of effort has been put into both this project and this `README` file. The documentation is by no means perfect but it should be a lot easier to use the program now.

At the same time, I'm pretty much done with it now, while a lot of features aren't implemented/are very buggy, the project is done in school and I've gotten the data I wanted.

**Actual code / cleaning up this mess is always appriciated**, but I'm afraid I can't code suggestions for features without a lot of work already done.
