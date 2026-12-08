"""Read saved band_cal output without plotting."""


def read_band_data(filename):
    """Read the bands, node positions and labels from band_1.dat."""
    import numpy as np
    bands = []
    current_band = []
    nodes = []
    labels = []

    with open(filename, 'r') as f:
        for line in f:
            if line.startswith('# k_node'):
                nodes = [float(x) for x in line.split()[2:]]
            elif line.startswith('# k_lable'):
                raw_labels = line.split()[2:]
                labels = []
                for label in raw_labels:
                    if 'GAMMA' in label.upper():
                        labels.append(r'$\Gamma$')
                    else:
                        clean = label.replace('$', '')
                        labels.append(f"${clean}$")
            elif line.strip() and not line.startswith('#'):
                current_band.append([float(x) for x in line.split()])
            elif not line.strip() and current_band:
                bands.append(np.array(current_band))
                current_band = []
        if current_band:
            bands.append(np.array(current_band))

    return bands, nodes, labels
