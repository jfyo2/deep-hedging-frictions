import numpy as np 
import matplotlib.pyplot as plt 
from src.config import * 


def generate_deephedge_accuracy_diagnostic_plots(ts, deephedges, deltahedges, percentage=False):
    """Generates diagnostic plots to compare the deep hedge with the delta hedge.
    Note: ts is the array of times matching the hedging arrays."""
    assert deephedges.shape[1] == deltahedges.shape[1], "The shapes of the hedge arrays do not match." 
    assert deephedges.shape[1] == ts.shape[0], "The shapes of the time array does not match the hedge arrays." 
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: we do a hex density plot where (x,y) are (BSM delta, deep hedging delta) at the end  
    ax[0].plot([0, 100], [0, 100], "y--", lw=2, label="Perfect Replication")

    for i in range(len(deephedges[0])):
        hb = ax[0].hexbin(deltahedges[:,i], deephedges[:,i], gridsize=50, bins="log", cmap="plasma", mincnt=1)
        ax[0].set_title(f"Black-Scholes Delta vs Deep Hedging Delta")
    
    ax[0].set_xlabel("Black-Scholes delta")
    ax[0].set_ylabel("Deep Hedging delta")
    ax[0].legend()
    fig.colorbar(hb, ax=ax[0], label="log_10 count")

    # Plot 2: Error by time to expiry 
    # These tables store the mean/RMS error arrays like this: the nth entry in mean_error_table 
    # is the average of the nth entry errors in the deep/delta hedging arrays.
    if percentage == False:
        err = deephedges - deltahedges
    else: 
        # Note: Because deltahedges goes to 0 as t->expiry, in some cases this leads to 
        # percentage error diverging. Therefore we clamp to 100% to handle this issue
        # Also: we will take only positive percentages. 
        err = np.clip(np.abs(100 * (deephedges - deltahedges) / deltahedges), 0, 100)
        
    mean_error_table = err.mean(axis=0)

    # Since we take the absolute value for percentages, there is no reason to compute MAE 
    # in this regime. So we only do it if percentage is false. 
    if percentage == False:
        mae_error_table = np.abs(err).mean(axis=0)
    rms = lambda predicted, actual : np.sqrt(((predicted - actual) ** 2).mean(axis=0))
    RMS_error_table = rms(deephedges, deltahedges)

    if percentage == False: 
        labels = ["Mean Error (DH delta - BSM delta)", "Mean Absolute Error (|DH delta - BSM delta|)", "RMS Error", 
                  "Error", "Deep Hedging Error by Time"]
    else: 
        labels = ["Mean Percentage Error", "Mean Absolute Percentage Error", "RMS Percentage Error", 
                  "Percentage Error", "Deep Hedging Percentage Error by Time"]
        
    ax[1].plot(ts, mean_error_table, 'o-', color='r', label=labels[0])
    if percentage == False:
        ax[1].plot(ts, mae_error_table, 'x-', color='b', label=labels[1])
    ax[1].plot(ts, RMS_error_table, 's--', color='purple', label=labels[2])
    ax[1].set_xlabel(f"Time Elapsed (expiry at {T})")
    ax[1].set_ylabel(labels[3])
    ax[1].set_title(labels[4])
    ax[1].legend()


    # Plot 3: Distribution of errors     
    ax[2].hist(err.flatten(), bins=100, color='b', density=True)
    
    if percentage == False: 
        ax[2].set_xlabel("Error (DH delta - BSM delta)")
        ax[2].set_title("Deep Hedging Error Histogram")
    else: 
        ax[2].set_xlabel("Percentage Error")
        ax[2].set_title("Deep Hedging Percentage Error Histogram")
        
    ax[2].set_ylabel("Frequency")
    ax[2].axvline(0, color="r", ls="--", lw=2)

    return err





def generate_deephedge_accuracy_diagnostic_plots_at_times(ts, deephedges, deltahedges, times, percentage=False):
    """Generates diagnostic plots to compare the deep hedge with the delta hedge, using the data at 
    a given time only.
    Note: ts is the array of times matching the hedging arrays."""
    assert deephedges.shape[1] == deltahedges.shape[1], "The shapes of the hedge arrays do not match." 
    assert deephedges.shape[1] == ts.shape[0], "The shapes of the time array does not match the hedge arrays." 

    
    idxs = times / ( T / len(deltahedges[0]))

    # check to make sure idxs values are all integers. if not, this means the times 
    # do not line up with the grid on which deephedges and deltahedges were computed.
    # Note that we will convert to integers anyway.
    if not np.all(np.abs(idxs - np.floor(idxs)) < 1e-9):
        print("Warning: One of the times is not a grid point of the hedges.") 
        print("Make sure all of your times are multiples of hedging_interval.")
        print("The offending value will be rounded to the nearest integer.")
    
    idxs = idxs.astype(int)

    fig, ax = plt.subplots(len(idxs), 2, figsize=(18, 5 * len(idxs)))

    errs = []
    for i, idx in enumerate(idxs):        
        # Plot 1: hex density plot
        ax[i, 0].plot([0, 100], [0, 100], "y--", lw=2, label="Perfect Replication")
        hb = ax[i, 0].hexbin(deltahedges[:,idx], deephedges[:,idx], gridsize=50, bins="log", cmap="plasma", mincnt=1)
        ax[i, 0].set_title(f"Black-Scholes Delta vs Deep Hedging Delta at time={times[i]}")
        ax[i, 0].set_xlabel("Black-Scholes delta")
        ax[i, 0].set_ylabel("Deep Hedging delta")
        ax[i, 0].legend()
        fig.colorbar(hb, ax=ax[i, 0], label="log_10 count")

    
        # Plot 2: Distribution of errors 
        if percentage == False:
            err = deephedges[:,idx] - deltahedges[:,idx]
        else:
            # Note: Because deltahedges goes to 0 as t->expiry, in some cases this leads to 
            # percentage error diverging. Therefore we clamp to 100% to handle this issue
            # Also: we will take only positive percentages. 
            err = np.clip(np.abs(100 * (deephedges[:,idx] - deltahedges[:,idx]) / deltahedges[:,idx]), 0, 100)
        
        errs.append(err)
        ax[i, 1].hist(err, bins=100, color='b', density=True)
        if percentage == False: 
            ax[i, 1].set_xlabel("Error (DH delta - BSM delta)")
            ax[i, 1].set_title("Deep Hedging Error Histogram")
        else: 
            ax[i, 1].set_xlabel("Percentage Error")
            ax[i, 1].set_title("Deep Hedging Percentage Error Histogram")
            
        ax[i, 1].set_ylabel("Frequency")
        ax[i, 1].axvline(0, color="r", ls="--", lw=2)

    return errs