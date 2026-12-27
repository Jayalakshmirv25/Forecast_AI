import React from 'react';
import { Sparkles, AlertCircle, Loader2 } from 'lucide-react';

export const KpiCard: React.FC<{
  label: string;
  value: string | number;
  sub?: string;
  accent?: 'indigo' | 'emerald' | 'amber' | 'rose' | 'cyan';
  icon?: React.ReactNode;
}> = ({ label, value, sub, accent = 'indigo', icon }) => {
  const accentStyles = {
    indigo: { bar: 'bg-blue-600', badge: 'bg-blue-50 text-blue-700 border-blue-100' },
    emerald: { bar: 'bg-emerald-600', badge: 'bg-emerald-50 text-emerald-700 border-emerald-100' },
    amber: { bar: 'bg-amber-500', badge: 'bg-amber-50 text-amber-700 border-amber-100' },
    rose: { bar: 'bg-rose-600', badge: 'bg-rose-50 text-rose-700 border-rose-100' },
    cyan: { bar: 'bg-teal-600', badge: 'bg-teal-50 text-teal-700 border-teal-100' },
  };
  const st = accentStyles[accent];

  return (
    <div className="enterprise-card relative overflow-hidden rounded-xl p-4 transition hover:shadow-md">
      <div className={`absolute inset-x-0 top-0 h-0.5 ${st.bar}`} />
      <div className="flex items-start justify-between gap-2">
        <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">{label}</div>
        {icon && <div className={`rounded-lg border p-1.5 ${st.badge}`}>{icon}</div>}
      </div>
      <div className="tabular-nums mt-2 text-2xl font-bold tracking-tight text-slate-900">{value}</div>
      {sub && <div className="mt-1 text-xs text-slate-500">{sub}</div>}
    </div>
  );
};

export const InsightBanner: React.FC<{ insights?: string[]; title?: string }> = ({
  insights = [],
  title = 'Executive AI Takeaways',
}) => {
  if (!insights.length) return null;
  return (
    <div className="rounded-xl border border-blue-200/80 bg-gradient-to-r from-blue-50/90 via-white to-teal-50/60 p-4 shadow-xs">
      <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-blue-700">
        <div className="flex h-6 w-6 items-center justify-center rounded-lg bg-blue-600 text-white">
          <Sparkles className="h-3.5 w-3.5" />
        </div>
        <span>{title}</span>
      </div>
      <ul className="mt-2.5 grid grid-cols-1 gap-1.5 text-sm text-slate-700 md:grid-cols-2">
        {insights.map((line, i) => (
          <li key={i} className="flex items-start gap-2 rounded-lg bg-white/70 px-3 py-2 border border-slate-200/60">
            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-blue-600" />
            <span className="leading-snug">{line}</span>
          </li>
        ))}
      </ul>
    </div>
  );
};

export const ErrorAlert: React.FC<{ message: string | null }> = ({ message }) => {
  if (!message) return null;
  return (
    <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 shadow-xs">
      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
      <span>{message}</span>
    </div>
  );
};

export const LoadingOverlay: React.FC<{ label?: string }> = ({ label = 'Computing analytics...' }) => (
  <div className="enterprise-card flex flex-col items-center justify-center gap-3 rounded-xl p-12 text-sm text-slate-600">
    <div className="flex h-10 w-10 items-center justify-center rounded-full bg-blue-50 text-blue-600">
      <Loader2 className="h-5 w-5 animate-spin" />
    </div>
    <span className="font-medium text-slate-700">{label}</span>
  </div>
);

export const Panel: React.FC<{
  title: string;
  subtitle?: string;
  badge?: string;
  right?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}> = ({ title, subtitle, badge, right, children, className = '' }) => (
  <div className={`enterprise-card rounded-2xl p-5 ${className}`}>
    <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3.5">
      <div>
        <div className="flex items-center gap-2">
          <h3 className="text-sm font-bold tracking-tight text-slate-900">{title}</h3>
          {badge && (
            <span className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-slate-600">
              {badge}
            </span>
          )}
        </div>
        {subtitle && <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>}
      </div>
      {right}
    </div>
    {children}
  </div>
);

export const SelectField: React.FC<{
  label: string;
  value: string | number;
  onChange: (v: string) => void;
  options: { label: string; value: string }[];
  className?: string;
}> = ({ label, value, onChange, options, className = '' }) => (
  <label className={`flex flex-col gap-1 text-xs ${className}`}>
    <span className="font-semibold text-slate-600">{label}</span>
    <select
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 shadow-2xs outline-none transition focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15"
    >
      {options.map((opt) => (
        <option key={opt.value} value={opt.value}>
          {opt.label}
        </option>
      ))}
    </select>
  </label>
);

/** Clean lightweight Markdown renderer for AI Assistant responses (headings, bold, inline code, lists). */
export const MarkdownText: React.FC<{ content: string }> = ({ content }) => {
  const renderInline = (text: string) => {
    const parts = text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
    return parts.map((part, i) => {
      if (part.startsWith('`') && part.endsWith('`')) {
        return (
          <code
            key={i}
            className="rounded border border-slate-200 bg-slate-100 px-1.5 py-0.5 font-mono text-[11.5px] font-medium text-blue-700"
          >
            {part.slice(1, -1)}
          </code>
        );
      }
      if (part.startsWith('**') && part.endsWith('**')) {
        return (
          <strong key={i} className="font-semibold text-slate-900">
            {part.slice(2, -2)}
          </strong>
        );
      }
      return <React.Fragment key={i}>{part}</React.Fragment>;
    });
  };

  const lines = content.split('\n');
  return (
    <div className="space-y-1.5 text-sm leading-relaxed text-slate-700">
      {lines.map((line, idx) => {
        const trimmed = line.trim();
        if (!trimmed) return <div key={idx} className="h-1" />;
        if (trimmed.startsWith('### ')) {
          return (
            <h4 key={idx} className="pt-1 text-sm font-bold text-slate-900">
              {renderInline(trimmed.slice(4))}
            </h4>
          );
        }
        if (trimmed.startsWith('## ')) {
          return (
            <h3 key={idx} className="pt-1 text-base font-bold text-slate-900">
              {renderInline(trimmed.slice(3))}
            </h3>
          );
        }
        if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
          return (
            <div key={idx} className="flex items-start gap-2 pl-1">
              <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-blue-600" />
              <span>{renderInline(trimmed.slice(2))}</span>
            </div>
          );
        }
        return <p key={idx}>{renderInline(trimmed)}</p>;
      })}
    </div>
  );
};
