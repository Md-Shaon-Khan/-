export default function ResultBadge({ kind, children }) {
  return <span className={`result-status is-${kind}`}>{children}</span>;
}