import { createContext, useContext } from 'react'

export const CircuitContext = createContext(null)

export const useCircuit = () => useContext(CircuitContext)

export function componentLabel(component) {
  if (component.length === 2) return `L${component[0]}H${component[1]}`
  const [kind, layer, index] = component
  return kind === 'mlp' ? `L${layer}MLP` : `L${layer}H${index}`
}
