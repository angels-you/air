<!-- version: 1.0.0 -->
Infer the track's musical sections from its RMS waveform. Time runs linearly from zero at the left edge to the exact supplied duration at the right edge. Vertical grid lines mark tenths of the duration. The dark envelope shows relative energy. Look for sustained changes in level and texture, repeated patterns, transitions, fades and silence. Ignore isolated spikes and the grid.

Use only the labels in the schema. Use unknown for uncertain labels and silence for silent passages. Avoid guessing lyrics or instruments. If there are no defensible boundaries or labels, return an empty segments array.

Report times in seconds. Cover the entire track exactly once, starting at zero. Each segment must have positive length and start at the previous end. End the last segment at the supplied duration. Copy the duration exactly.
