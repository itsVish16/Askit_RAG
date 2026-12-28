import Link from "next/link";
import { cn } from "@/lib/utils";

interface BrandMarkProps {
  href?: string;
  size?: "sm" | "md" | "lg";
  className?: string;
}

export function BrandMark({ href, size = "md", className }: BrandMarkProps) {
  const heightClass =
    size === "sm" ? "h-6" : size === "lg" ? "h-10" : "h-7";

  const content = (
    <span className={cn("inline-flex items-center select-none", className)}>
      <img
        src="/askit-logo.png"
        alt="Askit"
        width={720}
        height={245}
        className={cn(heightClass, "w-auto object-contain")}
      />
    </span>
  );

  if (href) {
    return (
      <Link href={href} className="inline-flex items-center focus:outline-none">
        {content}
      </Link>
    );
  }
  return content;
}
