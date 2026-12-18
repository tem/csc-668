import torch
import numpy as np
import copy
from typing import Self

from numpy import any, ndarray, dtype, float64
import random

from collections import deque

from scipy import ndimage

from PIL import Image
from IPython.display import display

from skimage import measure
import time
from datetime import datetime as dt


BLUE_RGB = (135, 206, 235)
BROWN_RGB = (137, 81, 41)

WINDOW_RADIUS = 10

LAND_TARGET_PERCENT = 18

SOLIDITY_REWARD_MULTIPLIER = 1.5


class NeuralNet:
    def __init__(self, num_hidden_nodes):
        self.num_hidden_nodes = num_hidden_nodes

        pixel_in_features = 5 + 1 + ((2 * WINDOW_RADIUS + 1) ** 2) # step percentage, noise, edge distances (4), max_x, max_y, window
        stop_in_features = 2 # step / max_steps, matrix.mean()
        self.pixel_input_layer = torch.nn.Sequential(
            torch.nn.Linear(pixel_in_features, num_hidden_nodes),
            torch.nn.ReLU()
        )
        self.stop_input_layer = torch.nn.Sequential(
            torch.nn.Linear(stop_in_features, num_hidden_nodes),
            torch.nn.ReLU()
        )
        self.shared = torch.nn.Sequential(
            torch.nn.Linear(num_hidden_nodes, num_hidden_nodes),
            torch.nn.ReLU()
        )
        self.pixel_head = torch.nn.Linear(num_hidden_nodes, 2) # 0 (sea) or 1 (land)
        self.stop_head = torch.nn.Linear(num_hidden_nodes, 2) # 0 (continue) or 1 (stop)

        for layer in (self.pixel_input_layer[0], self.stop_input_layer[0], self.shared[0], self.pixel_head, self.stop_head):
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

        self.network = torch.nn.ModuleList([self.pixel_input_layer, self.stop_input_layer, self.shared, self.pixel_head, self.stop_head])
        self.network.eval()

    def _sample(self, state, input_layer, head, use_argmax):
        with torch.no_grad():
            logits = head(self.shared(input_layer(
                torch.from_numpy(state.reshape(-1).astype(np.float32)).unsqueeze(0)
            )))
            probabilities = torch.softmax(logits, dim=1).squeeze(0).numpy()

        if use_argmax:
            return int(np.argmax(probabilities))
        else:
            return np.random.choice(2, p=probabilities)

    def decide_pixel(self, state):
        """Returns 0 (sea) or 1 (land)."""

        return self._sample(state, self.pixel_input_layer, self.pixel_head, False)

    def decide_stop(self, state):
        """Returns 0 (continue) or 1 (stop)."""

        return self._sample(state, self.stop_input_layer, self.stop_head, True)

    def bud_mutate(self, sigma: float = 0.10) -> Self:
        """'Buds' and returns a new neural net, whose weights are tweaked
        ('mutated') from its parent's.

        Increase sigma for greater mutation."""

        child: NeuralNet = copy.deepcopy(self)
        with torch.no_grad():
            for param in child.network.parameters():
                param.add_(torch.randn_like(param) * sigma)
        child.network.eval()
        return child

def produce_noise(shape):
    raw = np.random.random(shape)
    smooth = ndimage.gaussian_filter(raw, sigma=8)
    smooth = (smooth - smooth.mean()) / (smooth.std() + 1e-8)
    return np.clip(smooth / 2, -1, 1)

def render_image_from_matrix_once(matrix: ndarray[any]) -> Image:
    img: Image = Image.new('RGB', (200, 200), 'white')
    for x in range(0, matrix.shape[0]):
        for y in range(0, matrix.shape[1]):
            if matrix[x, y] == 0:
                img.putpixel((x, y), BLUE_RGB)
            elif matrix[x, y] == 1:
                img.putpixel((x, y), BROWN_RGB)
    return img

def generate_max_steps():
    return int(np.round(
        np.random.default_rng().lognormal(mean=np.log(200), sigma=0.33, size=10)
    ).astype(int)[0])

def calculate_edge_distances(
        point: tuple[int, int],
        dimensions: tuple[int, int]
) -> list[float]:
    """Takes a point and dimensions of a rectangle and returns the distance
    from the point to the north, east, south, and west edges, respectively."""

    return [
        point[1] / dimensions[1],                   # North
        (dimensions[0] - point[0]) / dimensions[0], # East
        (dimensions[1] - point[1]) / dimensions[1], # South
        point[0] / dimensions[0]                    # West
    ]

def evaluate_world(world) -> float:
    """Reward function."""

    total = 0

    land = world == 1
    land_percent = land.mean() * 100
    land_term = 100 - 5 * abs(land_percent - LAND_TARGET_PERCENT)
    total += land_term

    se = solidity_reward(world, 0.75) * SOLIDITY_REWARD_MULTIPLIER
    total += se

    print(f'\t\t{int(total)} (land_term {int(land_term)}, se {int(se)}) and land_percent {int(land_percent)}')

    return total

def solidity_reward(world, target=0.75, min_area=150):
    land = world == 1
    props = [p for p in measure.regionprops(measure.label(land)) if p.area >= min_area]
    if not props:
        return -100
    s = sum(p.solidity * p.area for p in props) / sum(p.area for p in props)
    return 100 - 300 * abs(s - target)

def plant_seeds_and_grow(nn, matrix):
    """This plants a seed in an (x,y) coordinate and then grows land
    from there via a procedural BFS."""

    noise = produce_noise(matrix.shape)

    max_steps = generate_max_steps() # Hard limit on the number of steps

    max_x = matrix.shape[0] - 1
    max_y = matrix.shape[1] - 1

    num_seeds = 1
    seeds: list[tuple[int, int]] = []
    for _ in range(num_seeds):
        seeds.append((random.randint(100, 100), random.randint(100, 100)))

    for seed in seeds:
        matrix[seed[0] - 1, seed[1] - 1] = 1

    space_left = True # True while landmass hasn't hit edge
    for seed in seeds:
        if seed[0] - 1 < 0 or seed[0] + 1 > max_x or seed[1] - 1 < 0 or seed[1] + 1 > max_y:
            space_left = False

    coast = deque()
    for seed in seeds:
        coast.append(seed)
    step = 1
    stop = False
    while space_left and coast and step < max_steps and stop is False:
        batch = [coast.popleft() for _ in range(len(coast))]
        random.shuffle(batch)
        deferred = []

        for point in batch:
            if point[0] - 1 < 0 or point[0] + 1 > max_x or point[1] - 1 < 0 or point[1] + 1 > max_y:
                space_left = False
                continue

            if random.random() >= 0.5:
                deferred.append(point)
                continue

            for dx, dy in [(0, -1), (1, 0), (0, 1), (-1, 0)]:
                nx, ny = point[0] + dx, point[1] + dy
                if matrix[nx, ny] == 0:
                    state = [step / max_steps, noise[nx, ny]]
                    state.extend(calculate_edge_distances((nx, ny), (max_x, max_y)))
                    state.extend(generate_window(nx, ny, max_x, max_y, WINDOW_RADIUS, matrix))
                    if nn.decide_pixel(np.array(state)) == 1:
                        matrix[nx, ny] = 1
                        coast.append((nx, ny))

        coast.extend(deferred)

        stop_decision = nn.decide_stop(np.array([step / max_steps, matrix.mean()]))
        if stop_decision == 1:
            stop = True
        step += 1

def generate_window(
        x: int, y: int,
        max_x: int, max_y: int,
        radius: int,
        matrix: ndarray[any]
) -> ndarray[tuple[int], dtype[float64]]:
    """Generates a 'window': a view of the world in the immediate
    vicinity of a given point. The radius determines how far out the window
    should extend in any given direction."""

    window = np.zeros((2 * radius + 1, 2 * radius + 1))
    for y2 in range(-radius, radius + 1):
        for x2 in range(-radius, radius + 1):
            if 0 <= x + x2 <= max_x and 0 <= y + y2 <= max_y:
                window[x2 + radius, y2 + radius] = matrix[x + x2, y + y2]
    return window.flatten()

def population_neuroevolution(
        num_gens: int = 20,
        pop_size: int = 10,
        elite_size: int = 6,
        sigma: float = 0.10
) -> NeuralNet:
    pop: list[NeuralNet] = [NeuralNet(10) for _ in range(pop_size)]

    tries = 2

    best_nn = None
    for i in range(num_gens):
        print(f'\tBeginning generation {i + 1} of {num_gens}...')
        rewards: dict[NeuralNet, int] = dict()
        for nn in pop:
            rewards[nn] = 0
            for _ in range(tries):
                world = np.random.choice([0], size=(200, 200)) # "Blank" (ocean) world
                plant_seeds_and_grow(nn, world)
                rewards[nn] += evaluate_world(world)
            rewards[nn] = int(rewards[nn] / tries)

        rankings = dict(sorted(rewards.items(), key=lambda item: item[1])) # nn:reward, ordered by ascending reward
        print('\t\t', end='')
        for key, val in rankings.items():
            print(f'{val}', end=' ')
        print()
        ranked_nets = list(rankings.keys()) # Neural nets ordered from low to high
        best_nn = ranked_nets[-1]
        elites = ranked_nets[-elite_size:]

        next_gen = list(elites)
        while len(next_gen) < pop_size:
            parent = random.choice(elites)
            child = parent.bud_mutate(sigma)
            next_gen.append(child)
        pop = next_gen
    return best_nn

def run_population_neuroevolution(
        num_gens: int = 20,
        pop_size: int = 10,
        elite_size: int = 6,
        sigma: float = 0.10
):
    best_nn = population_neuroevolution(num_gens=num_gens, pop_size=pop_size, elite_size=elite_size, sigma=sigma)

    final_world = np.random.choice([0], size=(200, 200))
    plant_seeds_and_grow(best_nn, final_world)
    img = render_image_from_matrix_once(final_world)
    now = dt.now()
    img.save(f'output-{now.date()}-{now.time()}.png')

def run_population_neuroevolution_n_times(
        n: int = 1,
        num_gens: int = 20,
        pop_size: int = 10,
        elite_size: int = 6,
        sigma: float = 0.10
):
    for i in range(n):
        print(f'========== Run {i + 1} of {n} ==========')
        run_population_neuroevolution(num_gens=num_gens, pop_size=pop_size, elite_size=elite_size, sigma=sigma)
        print()

def main():
    start = time.perf_counter()
    run_population_neuroevolution_n_times(1, num_gens=5, pop_size=12, elite_size=4, sigma=0.1)
    end = time.perf_counter()
    print(f"Done ({end - start:.4f} seconds).")

if __name__ == '__main__':
    main()
