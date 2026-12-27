"""
Phase 1 (Monitoring). In the paper's live system this is continuous HTTP
logging into a time-series database. Here, running as an offline replay
over historical data, this module's job is to hand back the next
deployment cycle's slice of already-collected data — standing in for
real-time monitoring.
"""

from data_loader import slice_days


def get_cycle_data(master_df, day):
    """Returns one day's worth of 'newly observed' data for cycle `day`."""
    return slice_days(master_df, day, day + 1)
