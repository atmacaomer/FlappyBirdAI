Flappy Bird AI with NEAT-Python
This project creates an AI capable of learning how to play Flappy Bird using NEAT (NeuroEvolution of Augmenting Topologies). Built with Python and the pygame library, the program starts with a generation of birds that know nothing about the game and evolves them over time until they play perfectly.

🧠 What is NEAT?
NEAT (NeuroEvolution of Augmenting Topologies) is a method for evolving artificial neural networks with a genetic algorithm.

Instead of a fixed neural network topology (like standard Deep Learning), NEAT starts with simple networks and makes them more complex over generations by adding new neurons and connections.

How it works in this project:
Population: The game starts with a population of birds (e.g., 20-50 birds).

Inputs: Each bird's neural network receives 4 inputs from the game environment:

The Bird's Y position.

Distance to the Top Pipe.

Distance to the Bottom Pipe.

Horizontal distance to the Next Pipe.

Output: The network has 1 output: Jump or Do Nothing.

Fitness Function: Birds are rewarded for staying alive and passing pipes. They are penalized (and removed) if they hit the ground or a pipe.

Evolution: When all birds die, the best performing birds ("parents") are selected to breed the next generation. Random mutations occur, allowing the AI to "learn" the optimal strategy.

🛠️ Installation
Clone the repository (or download the files):

git clone https://github.com/atmacaomer11/flappy-bird-neat.git
cd flappy-bird-neat
Install the required dependencies: You need Python installed. Then run:


pip install pygame neat-python


Ensure your directory looks like this for the code to run correctly:


├── images/                  # Folder containing game assets
│   ├── bird.png
│   ├── pipe.png
│   ├── background.png
│   └── ground.png
├── config-feedforward.txt   # NEAT configuration file
├── main.py                  # The main game and AI script
└── README.md
Note: Make sure you have the config-feedforward.txt file in the same directory. This file defines the parameters for the genetic algorithm (population size, mutation rates, etc.).

🚀 Usage
Run the main script to start the training process:


python main.py


You will see a window open with multiple birds trying to fly.

Generation 0: The birds will likely crash immediately.

Generation 1-5: The birds will start realizing that jumping prevents falling.

Generation 10+: The birds will usually master the pipe obstacles.

⚙️ Configuration
The AI's behavior is heavily dependent on the config-feedforward.txt file. You can tweak settings such as:

pop_size: How many birds are in each generation.

fitness_threshold: The score required to consider the game "won".

activation_default: The activation function (e.g., tanh, sigmoid).