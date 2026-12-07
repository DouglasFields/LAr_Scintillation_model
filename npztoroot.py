import numpy as np
import uproot

def convert_npz_to_root(
    npz_path='./georgia/layer_timing_histograms_summary_ppm_trgevtsAC_7500bins_fillfactor.npz',
    root_path='lar_xe_waveforms.root'
):
    """
    Reads the LAr-Xe .npz waveform file and writes each concentration and layer
    as a TH1F histogram into a CERN ROOT file, safely ignoring non-dictionary metadata.
    """
    print(f"Loading .npz file from {npz_path}...")
    npz = np.load(npz_path, allow_pickle=True)
    
    # Find a valid reference dictionary to get bin centers / dimensions
    bin_centers = None
    for k in npz.files:
        item = npz[k].item()
        if isinstance(item, dict) and 'bin_centers' in item:
            bin_centers = 2.0 * np.asarray(item['bin_centers'], dtype=float)
            break
            
    if bin_centers is None:
        bin_centers = 2.0 * np.arange(7500)

    n_bins = len(bin_centers)
    bin_width = bin_centers[1] - bin_centers[0] if n_bins > 1 else 2.0
    x_low = bin_centers[0] - 0.5 * bin_width
    x_high = bin_centers[-1] + 0.5 * bin_width
    edges = np.linspace(x_low, x_high, n_bins + 1)

    print(f"Creating ROOT file {root_path} using uproot...")
    
    with uproot.recreate(root_path) as root_file:
        for ppm_str in npz.files:
            item = npz[ppm_str].item()
            
            # Skip non-dictionary items (metadata counts, flags, etc.)
            if not isinstance(item, dict):
                print(f"  Skipping non-dictionary key: {ppm_str} (type: {type(item)})")
                continue
                
            ppm_tag = f"ppm_{ppm_str.replace('.', 'p')}"
            
            for layer_name, y_data in item.items():
                if layer_name == 'bin_centers':
                    continue
                
                y_arr = np.asarray(y_data, dtype=float)
                
                # Handle varying array lengths safely
                if len(y_arr) != n_bins:
                    curr_bins = len(y_arr)
                    curr_edges = np.linspace(x_low, x_high, curr_bins + 1)
                    hist = (y_arr, curr_edges)
                else:
                    hist = (y_arr, edges)
                
                hist_name = f"{ppm_tag}/layer_{layer_name}"
                root_file[hist_name] = hist
                print(f"  Wrote {ppm_str} ppm, layer '{layer_name}' -> {hist_name}")

    print(f"\nSuccessfully converted all waveforms to {root_path}!")

if __name__ == "__main__":
    convert_npz_to_root()