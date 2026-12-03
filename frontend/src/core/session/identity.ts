// Plugin switches mount a new client. Keep IDs distinct across clients and resets.
let sequence = 0
export function nextSessionId() { return ++sequence }
