function swapLRfuzzy(boneName, candidates) {
    if (!boneName || !Array.isArray(candidates)) return null;
    const SIDE_MAP = {
        left: "right",
        right: "left",
        l: "r",
        r: "l",
    };
    const toTokens = (name) =>
        name
            .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
            .toLowerCase()
            .split(/[^a-z0-9]+/)
            .filter(Boolean);
    const sourceTokens = toTokens(boneName);
    const sourceSides = new Set(sourceTokens.filter((t) => SIDE_MAP[t]));
    if (sourceSides.size === 0) return null;
    const flipTokens = (tokens) =>
        tokens.map((t) => SIDE_MAP[t] ?? t);
    const stripSides = (tokens) =>
        tokens.filter((t) => !SIDE_MAP[t]);
    const isOppositeSide = (tokens) => {
        const sides = new Set(tokens.filter((t) => SIDE_MAP[t]));
        if (sides.size === 0) return false;
        return [...sides].every((s) => !sourceSides.has(s));
    };
    const targetKey = flipTokens(sourceTokens).join(" ");
    for (const candidate of candidates) {
        if (candidate === boneName) continue;
        const candTokens = toTokens(candidate);
        if (isOppositeSide(candTokens) && candTokens.join(" ") === targetKey) {
            return candidate;
        }
    }
    const targetCore = stripSides(sourceTokens).join(" ");
    if (!targetCore) return null;
    return (
        candidates.find((candidate) => {
            if (candidate === boneName) return false;
            const candTokens = toTokens(candidate);
            return (
                isOppositeSide(candTokens) && stripSides(candTokens).join(" ") === targetCore
            );
        }) ?? null
    );
}