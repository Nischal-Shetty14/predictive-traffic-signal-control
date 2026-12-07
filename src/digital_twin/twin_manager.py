from src.utils.logger import logger

class TrafficDigitalTwin:
    """
    Manager for the Traffic Digital Twin system.
    Replicates real-time intersection states for analysis, replaying, and optimization.
    """
    def __init__(self, db_manager):
        self.db = db_manager
        self.current_state = {}
        logger.info("Traffic Digital Twin Manager initialized.")

    def update_state(self, lane_id, vehicle_count, queue_length, avg_wait_time, signal_state, predicted_flow,
                     video_time_s=0.0, session_id=None):
        """
        Updates the virtual replica of the intersection state.
        """
        state_entry = {
            "video_time_s": float(video_time_s),
            "lane_id": lane_id,
            "vehicle_count": vehicle_count,
            "queue_length": queue_length,
            "avg_wait_time": avg_wait_time,
            "signal_state": signal_state,
            "predicted_flow": predicted_flow
        }
        
        self.current_state[lane_id] = state_entry
        
        # Persist to Digital Twin table
        if session_id is not None:
            self.db.save_twin_snapshot(session_id, video_time_s, signal_state, {lane_id: state_entry})
        else:
            self.db.save_digital_twin_state(state_entry)
        
    def get_lane_history(self, lane_id, limit=100):
        """
        Retrieves historical states for a specific lane from the Digital Twin.
        """
        return self.db.get_digital_twin_history(lane_id, limit)

    def sync_with_simulation(self, sumo_data):
        """
        Synchronizes the digital twin state with external simulation data (e.g., SUMO).
        """
        logger.info("Synchronizing Digital Twin with supplied simulation measurements...")
        for lane_id, values in sumo_data.items():
            self.update_state(lane_id=lane_id, vehicle_count=int(values.get("vehicle_count", 0)),
                              queue_length=int(values.get("queue_length", 0)),
                              avg_wait_time=float(values.get("avg_wait_time", 0.0)),
                              signal_state=str(values.get("signal_state", "recommendation_only")),
                              predicted_flow=float(values.get("predicted_flow", 0.0)),
                              video_time_s=float(values.get("video_time_s", 0.0)),
                              session_id=values.get("session_id"))
